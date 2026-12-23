import AVFoundation
import CoreAudio

/// A microphone or a loudspeaker as the Mac names it. `uid` stays the same over restarts and replugging, `id` does not.
struct AudioDevice: Identifiable, Equatable {
    let id: AudioDeviceID
    let uid: String
    let name: String
    let inputs: Int
    let outputs: Int
}

struct VoiceError: LocalizedError {
    let text: String
    var refused = false                 // the Mac's permission for the microphone is missing
    init(_ t: String, refused: Bool = false) { text = t; self.refused = refused }
    var errorDescription: String? { text }
}

enum Devices {
    private static func address(_ s: AudioObjectPropertySelector, _ scope: AudioObjectPropertyScope = kAudioObjectPropertyScopeGlobal) -> AudioObjectPropertyAddress {
        AudioObjectPropertyAddress(mSelector: s, mScope: scope, mElement: kAudioObjectPropertyElementMain)
    }
    private static func string(_ id: AudioObjectID, _ s: AudioObjectPropertySelector) -> String {
        var a = address(s), size = UInt32(MemoryLayout<Unmanaged<CFString>?>.size)
        var v: Unmanaged<CFString>?
        guard AudioObjectGetPropertyData(id, &a, 0, nil, &size, &v) == noErr, let v else { return "" }
        return v.takeRetainedValue() as String
    }
    private static func channels(_ id: AudioObjectID, _ scope: AudioObjectPropertyScope) -> Int {
        var a = address(kAudioDevicePropertyStreamConfiguration, scope), size: UInt32 = 0
        guard AudioObjectGetPropertyDataSize(id, &a, 0, nil, &size) == noErr, size > 0 else { return 0 }
        let p = UnsafeMutableRawPointer.allocate(byteCount: Int(size), alignment: MemoryLayout<AudioBufferList>.alignment)
        defer { p.deallocate() }
        guard AudioObjectGetPropertyData(id, &a, 0, nil, &size, p) == noErr else { return 0 }
        return UnsafeMutableAudioBufferListPointer(p.assumingMemoryBound(to: AudioBufferList.self)).reduce(0) { $0 + Int($1.mNumberChannels) }
    }

    /// Every device with sound in or out. The pair macOS makes up for its own echo cancelling is left out.
    static func all() -> [AudioDevice] {
        var a = address(kAudioHardwarePropertyDevices), size: UInt32 = 0
        let sys = AudioObjectID(kAudioObjectSystemObject)
        guard AudioObjectGetPropertyDataSize(sys, &a, 0, nil, &size) == noErr else { return [] }
        var ids = [AudioDeviceID](repeating: 0, count: Int(size) / MemoryLayout<AudioDeviceID>.size)
        guard AudioObjectGetPropertyData(sys, &a, 0, nil, &size, &ids) == noErr else { return [] }
        return ids.map { AudioDevice(id: $0, uid: string($0, kAudioDevicePropertyDeviceUID), name: string($0, kAudioObjectPropertyName),
                                     inputs: channels($0, kAudioDevicePropertyScopeInput), outputs: channels($0, kAudioDevicePropertyScopeOutput)) }
            .filter { ($0.inputs > 0 || $0.outputs > 0) && !$0.uid.isEmpty && !$0.name.hasPrefix("CADefaultDeviceAggregate") }
    }
    /// The one the Mac itself uses now.
    static func system(input: Bool) -> AudioDeviceID? {
        var a = address(input ? kAudioHardwarePropertyDefaultInputDevice : kAudioHardwarePropertyDefaultOutputDevice)
        var id = AudioDeviceID(0), size = UInt32(MemoryLayout<AudioDeviceID>.size)
        guard AudioObjectGetPropertyData(AudioObjectID(kAudioObjectSystemObject), &a, 0, nil, &size, &id) == noErr, id != 0 else { return nil }
        return id
    }
    /// The device chosen in the settings, when it is plugged in; nil means "what the Mac uses".
    static func chosen(_ uid: String, input: Bool, among all: [AudioDevice]) -> AudioDevice? {
        uid.isEmpty ? nil : all.first { $0.uid == uid && (input ? $0.inputs : $0.outputs) > 0 }
    }
    static func name(input: Bool, uid: String, among all: [AudioDevice]) -> String {
        if let d = chosen(uid, input: input, among: all) { return d.name }
        return system(input: input).flatMap { id in all.first { $0.id == id }?.name } ?? (input ? "No microphone" : "No loudspeaker")
    }
    static func use(_ id: AudioDeviceID, on unit: AudioUnit?) -> Bool {
        guard let unit else { return false }
        var d = id
        return AudioUnitSetProperty(unit, kAudioOutputUnitProperty_CurrentDevice, kAudioUnitScope_Global, 0, &d, UInt32(MemoryLayout<AudioDeviceID>.size)) == noErr
    }
}

/// The microphone as frames of 512 samples at 16 kHz, mono: what the listening rules take.
final class Mic {
    static let rate = 16000.0, frame = 512
    private var engine: AVAudioEngine?
    private var watch: NSObjectProtocol?
    /// Called on the main queue.
    var onFrame: ([Float]) -> Void = { _ in }
    var onLost: () -> Void = {}

    static func allowed() async -> Bool {
        switch AVCaptureDevice.authorizationStatus(for: .audio) {
        case .authorized: return true
        case .notDetermined: return await AVCaptureDevice.requestAccess(for: .audio)
        default: return false
        }
    }

    /// `cancelEcho`: the Mac's own echo cancelling, for loudspeakers. It takes the Mac's current devices and may change
    /// how everything else sounds, so it is off unless asked for.
    func start(device: AudioDeviceID?, cancelEcho: Bool) throws {
        stop()
        let e = AVAudioEngine(), input = e.inputNode
        if cancelEcho {
            try input.setVoiceProcessingEnabled(true)
            input.voiceProcessingOtherAudioDuckingConfiguration = .init(enableAdvancedDucking: false, duckingLevel: .min)
        } else if let device, !Devices.use(device, on: input.audioUnit) { throw VoiceError("That microphone can't be used.") }
        let from = input.outputFormat(forBus: 0)
        guard from.sampleRate > 0, from.channelCount > 0 else { throw VoiceError("The microphone gives no sound.") }
        guard Chunker(from: from).ready else { throw VoiceError("The microphone's sound can't be read.") }
        // the tap takes whatever the device gives (a format of ours that the device no longer has is a crash), and the
        // converter follows the buffers
        let tap = Tap()
        input.installTap(onBus: 0, bufferSize: 2048, format: nil) { [weak self] buf, _ in
            if tap.chunker?.from != buf.format { tap.chunker = Chunker(from: buf.format) }
            for f in tap.chunker?.take(buf) ?? [] { DispatchQueue.main.async { self?.onFrame(f) } }
        }
        e.prepare(); try e.start()
        engine = e
        // unplugged, or the Mac switched devices: the rules are told, and try again
        watch = NotificationCenter.default.addObserver(forName: .AVAudioEngineConfigurationChange, object: e, queue: .main) { [weak self] _ in self?.onLost() }
    }
    func stop() {
        if let w = watch { NotificationCenter.default.removeObserver(w); watch = nil }
        engine?.inputNode.removeTap(onBus: 0); engine?.stop(); engine = nil
    }
}

private final class Tap: @unchecked Sendable { var chunker: Chunker? }          // the audio thread's own

/// Any sound format to 16 kHz mono, cut into frames. Used from the audio thread only (and from the self-test).
final class Chunker {
    let from: AVAudioFormat
    private let converter: AVAudioConverter?
    private let to = AVAudioFormat(commonFormat: .pcmFormatFloat32, sampleRate: Mic.rate, channels: 1, interleaved: false)!
    private var rest: [Float] = []
    var ready: Bool { converter != nil }
    init(from: AVAudioFormat) { self.from = from; converter = AVAudioConverter(from: from, to: to) }

    func take(_ buf: AVAudioPCMBuffer) -> [[Float]] {
        guard let converter, buf.frameLength > 0,
              let out = AVAudioPCMBuffer(pcmFormat: to, frameCapacity: AVAudioFrameCount(Double(buf.frameLength) * Mic.rate / buf.format.sampleRate) + 32) else { return [] }
        var given = false
        var err: NSError?
        converter.convert(to: out, error: &err) { _, status in
            if given { status.pointee = .noDataNow; return nil }
            given = true; status.pointee = .haveData; return buf
        }
        guard err == nil, let p = out.floatChannelData?[0] else { return [] }
        rest.append(contentsOf: UnsafeBufferPointer(start: p, count: Int(out.frameLength)))
        var frames: [[Float]] = []
        while rest.count >= Mic.frame { frames.append(Array(rest[..<Mic.frame])); rest.removeFirst(Mic.frame) }
        return frames
    }
}

/// The agent's voice: clips played one after the other on the loudspeaker that was chosen.
@MainActor
final class Speaker {
    private var engine = AVAudioEngine()
    private var player = AVAudioPlayerNode(), tones = AVAudioPlayerNode()
    private var wired: AVAudioFormat?
    private var queue: [(clip: AVAudioPCMBuffer, text: String)] = []
    private var meter = Meter()
    private var device: AudioDeviceID?
    private var broken: AudioDeviceID?             // chosen, and it did not work: not tried again until another is chosen
    private(set) var playing = false
    private(set) var held = false
    private(set) var aloud: [String] = []          // the last sentences played: what the microphone may hear back
    private(set) var current = ""
    /// For the check that runs without a loudspeaker: every clip takes its time and nothing is heard.
    var dry = false
    private var turn = 0                           // a clip that ends after a stop belongs to an older number
    private var watch: NSObjectProtocol?
    var onChange: () -> Void = {}
    /// The chosen loudspeaker did not work (the Mac's own was tried instead), or none did.
    var onTrouble: (String) -> Void = { _ in }

    var busy: Bool { playing || !queue.isEmpty }
    /// How loud the voice is at this moment, 0 to about 0.3; 0 between two sentences.
    var level: Float { playing && !held ? meter.value : 0 }

    /// `again`: the owner chose it just now, so a device that failed before is tried once more.
    func use(_ id: AudioDeviceID?, again: Bool = false) {
        if again { broken = nil }
        guard id != device, id == nil || id != broken else { return }
        device = id; broken = nil
        let was = queue; stop(); rebuild(); queue = was; next()
    }
    private func rebuild() {
        if let w = watch { NotificationCenter.default.removeObserver(w); watch = nil }
        engine.stop(); engine = AVAudioEngine(); player = AVAudioPlayerNode(); tones = AVAudioPlayerNode(); wired = nil; meter = Meter()
    }
    private func ready(_ format: AVAudioFormat) -> Bool {
        if wired == nil {
            if let d = device, !Devices.use(d, on: engine.outputNode.audioUnit) { return false }
            engine.attach(player); engine.attach(tones)
            engine.connect(player, to: engine.mainMixerNode, format: format)
            engine.connect(tones, to: engine.mainMixerNode, format: Speaker.toneFormat)
            let m = meter
            player.installTap(onBus: 0, bufferSize: 1024, format: format) { b, _ in m.take(b) }
            wired = format
            // headphones plugged or pulled, AirPods changing their mode: the engine stops, and the sentence in the air
            // with it. It is given up; the next one starts on what is there now.
            watch = NotificationCenter.default.addObserver(forName: .AVAudioEngineConfigurationChange, object: engine, queue: .main) { [weak self] _ in
                MainActor.assumeIsolated { guard let self else { return }; let rest = self.queue, was = self.held; self.turn += 1; self.playing = false; self.current = ""; self.rebuild(); self.queue = rest; self.held = was; self.next(); self.onChange() }
            }
        }
        guard wired == format else { return false }
        if !engine.isRunning { engine.prepare(); do { try engine.start() } catch { return false } }
        return true
    }

    /// One sentence, as the speech service sent it (WAV). False when it can't be played.
    @discardableResult func say(_ wav: Data, text: String) -> Bool {
        guard let clip = Speaker.clip(wav) else { return false }
        queue.append((clip, text)); next()
        return true
    }
    private func next() {
        guard !playing, !queue.isEmpty else { return }
        let (clip, text) = queue.removeFirst()
        if !dry, let w = wired, w != clip.format { rebuild() }        // (a tone came first, or the service changed its rate)
        if !dry, !ready(clip.format) {
            if device != nil { broken = device; device = nil; rebuild(); if ready(clip.format) { onTrouble("The chosen speaker does not work: reading on the Mac's own.") } }
            if !engine.isRunning || wired != clip.format { queue = []; rebuild(); onTrouble("No loudspeaker could be used."); onChange(); return }
        }
        playing = true; current = text; aloud = Array((aloud + [text]).suffix(3))
        let mine = turn
        if dry {
            meter.take(clip)
            Task { try? await Task.sleep(for: .seconds(Double(clip.frameLength) / clip.format.sampleRate)); guard turn == mine else { return }; playing = false; current = ""; next(); onChange() }
            onChange(); return
        }
        player.scheduleBuffer(clip, completionCallbackType: .dataPlayedBack) { [weak self] _ in
            DispatchQueue.main.async { guard let self, self.turn == mine else { return }; self.playing = false; self.current = ""; self.next(); self.onChange() }
        }
        if !held { player.play() }
        onChange()
    }
    /// Nothing more of this reply is heard.
    func stop() {
        turn += 1; queue = []; playing = false; current = ""; aloud = []; held = false
        if wired != nil { player.stop() }
        player.volume = 1
        onChange()
    }
    /// Somebody is talking: the voice waits where it is, and goes on if it was nothing.
    func pause(_ on: Bool) {
        guard on != held else { return }
        held = on
        guard wired != nil, playing else { return }
        if on { player.pause() } else { player.play() }
    }
    func duck(_ on: Bool) { player.volume = on ? 0.1 : 1 }

    nonisolated static let toneFormat = AVAudioFormat(standardFormatWithSampleRate: 44100, channels: 1)!
    /// Up: it listens. Down: it stopped.
    func chime(up: Bool) {
        guard !dry, ready(wired ?? Speaker.clipFormat), let b = Speaker.tone(up ? [660, 990] : [660, 440]) else { return }
        tones.scheduleBuffer(b, at: nil, options: .interrupts); tones.play()
    }
    nonisolated static func tone(_ notes: [Double]) -> AVAudioPCMBuffer? {
        let rate = toneFormat.sampleRate, n = Int(rate * 0.36)
        guard let b = AVAudioPCMBuffer(pcmFormat: toneFormat, frameCapacity: AVAudioFrameCount(n)), let p = b.floatChannelData?[0] else { return nil }
        b.frameLength = AVAudioFrameCount(n)
        for i in 0..<n {
            let t = Double(i) / rate
            let env = t < 0.02 ? t / 0.02 : exp(-(t - 0.02) * 16)
            var s = 0.0
            for (k, f) in notes.enumerated() where t >= Double(k) * 0.09 { s += sin(2 * .pi * f * t) }
            p[i] = Float(0.07 * env * s)
        }
        return b
    }

    nonisolated static let clipFormat = AVAudioFormat(standardFormatWithSampleRate: 24000, channels: 1)!
    /// A WAV of 16-bit or float samples as a buffer; nil for anything else.
    nonisolated static func clip(_ d: Data) -> AVAudioPCMBuffer? {
        func u32(_ at: Int) -> Int { Int(d[at]) | Int(d[at + 1]) << 8 | Int(d[at + 2]) << 16 | Int(d[at + 3]) << 24 }
        func u16(_ at: Int) -> Int { Int(d[at]) | Int(d[at + 1]) << 8 }
        let d = Data(d)                                           // indices from 0
        guard d.count > 44, d[0..<4] == Data("RIFF".utf8), d[8..<12] == Data("WAVE".utf8) else { return nil }
        var at = 12, tag = 0, channels = 0, rate = 0, bits = 0, body: Range<Int>?
        while at + 8 <= d.count {
            let name = String(decoding: d[at..<at + 4], as: UTF8.self), size = u32(at + 4), start = at + 8
            if name == "fmt ", start + 16 <= d.count { tag = u16(start); channels = u16(start + 2); rate = u32(start + 4); bits = u16(start + 14) }
            if name == "data" { body = start..<min(d.count, start + size); break }
            at = start + size + (size & 1)
        }
        guard let body, channels > 0, rate > 0, (tag == 1 && bits == 16) || (tag == 3 && bits == 32),
              let f = AVAudioFormat(standardFormatWithSampleRate: Double(rate), channels: 1) else { return nil }
        let step = bits / 8 * channels, n = body.count / step
        guard n > 0, let b = AVAudioPCMBuffer(pcmFormat: f, frameCapacity: AVAudioFrameCount(n)), let p = b.floatChannelData?[0] else { return nil }
        b.frameLength = AVAudioFrameCount(n)
        d.withUnsafeBytes { raw in
            for i in 0..<n {                                     // the first channel is enough for a voice
                let o = body.lowerBound + i * step
                p[i] = tag == 1 ? Float(raw.loadUnaligned(fromByteOffset: o, as: Int16.self)) / 32768 : raw.loadUnaligned(fromByteOffset: o, as: Float.self)
            }
        }
        return b
    }
}

/// How loud the last piece of sound was. Written on the audio thread, read on the main one: one number, no lock needed
/// for a meter.
final class Meter: @unchecked Sendable {
    private(set) var value: Float = 0
    func take(_ b: AVAudioPCMBuffer) {
        guard let p = b.floatChannelData?[0], b.frameLength > 0 else { value = 0; return }
        var s: Float = 0
        for i in 0..<Int(b.frameLength) { s += p[i] * p[i] }
        value = (s / Float(b.frameLength)).squareRoot()
    }
}
