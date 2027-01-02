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
    /// Tells, on the main queue, when the Mac's own choice of microphone changes. The result ends it.
    static func onInputChange(_ then: @escaping () -> Void) -> () -> Void {
        var a = address(kAudioHardwarePropertyDefaultInputDevice)
        let sys = AudioObjectID(kAudioObjectSystemObject)
        let block: AudioObjectPropertyListenerBlock = { _, _ in then() }
        guard AudioObjectAddPropertyListenerBlock(sys, &a, .main, block) == noErr else { return {} }
        return { var a = address(kAudioHardwarePropertyDefaultInputDevice); AudioObjectRemovePropertyListenerBlock(sys, &a, .main, block) }
    }
    private static func number(_ id: AudioObjectID, _ s: AudioObjectPropertySelector, _ scope: AudioObjectPropertyScope = kAudioObjectPropertyScopeGlobal) -> UInt32 {
        var a = address(s, scope), v: UInt32 = 0, size = UInt32(MemoryLayout<UInt32>.size)
        return AudioObjectGetPropertyData(id, &a, 0, nil, &size, &v) == noErr ? v : 0
    }
    /// Does this output fill the room, so that the microphone hears it? Not known for sure: a wrong "no" makes Ghost
    /// interrupt itself, a wrong "yes" only takes away talking over it, so what is not clearly for the ears is loud.
    static func loud(transport: UInt32, source: UInt32, name: String) -> Bool {
        let n = name.lowercased(), ears = ["headphone", "headset", "earphone", "earbud", "earpods", "airpods", "buds", "beats", "wh-1000", "wf-1000", "quietcomfort"].contains { n.contains($0) }
        switch transport {
                // the Mac's own speakers, and its jack: macOS calls that "External Headphones" whatever is plugged in, and
        // on the operator's desk it is a pair of loudspeakers (12-23). Real headphones there: set Headphones.
        case kAudioDeviceTransportTypeBuiltIn: return true
        default: return !ears
        }
    }
    static func loud(_ id: AudioDeviceID) -> Bool {
        loud(transport: number(id, kAudioDevicePropertyTransportType), source: number(id, kAudioDevicePropertyDataSource, kAudioDevicePropertyScopeOutput), name: string(id, kAudioObjectPropertyName))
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
    private var capture: Capture?
    private var watch: [NSObjectProtocol] = []
    private var follow: (() -> Void)?           // ends the watch on the Mac's own choice of microphone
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

    /// How many openings the last start took, and how each went: for the check on a real Mac.
    private(set) var tries = 0
    private(set) var gives: [String] = []
    private var got = 0                 // frames of what is open now (main queue)
    private var turn = 0                // which opening: a frame of one that was given up is dropped
    private var asks = 0                // which start: a stop from outside ends it
    private var opening = false         // a change under a start is part of the start, not a lost microphone

    /// A wireless headset changes its sound format at the moment its microphone opens (48 kHz for music, 24 or 16 for
    /// a call). An audio engine is set up for the format it found, and then does not start or starts and gives nothing
    /// (seen with AirPods: error -10868). So the microphone is read as a capture session, which follows the device, and
    /// an opening counts only when sound arrives.
    @MainActor func start(device: AudioDeviceID?) async throws {
        var last: Error?, unreadable = false
        asks += 1
        let ask = asks
        gives = []; opening = true
        defer { if asks == ask { opening = false } }
        for n in 1...3 {
            if n > 1 { try await Task.sleep(for: .milliseconds(300)) }
            guard asks == ask else { throw CancellationError() }
            tries = n
            do { try await openCapture(device) }
            catch let e as VoiceError { close(); throw e }      // no such device: trying again changes nothing
            catch { close(); last = error; gives.append("no start"); continue }
            // a headset takes a moment to change to its call sound
            for _ in 0..<25 where got == 0 && asks == ask { try? await Task.sleep(for: .milliseconds(100)) }
            guard asks == ask else { throw CancellationError() }
            if Task.isCancelled { close(); throw CancellationError() }
            if got > 0 { gives.append("sound"); follow = device == nil ? Devices.onInputChange { [weak self] in self?.lost() } : nil; return }
            last = nil; unreadable = (capture?.refused ?? 0) > 0; gives.append(unreadable ? "a format that can't be read" : "silent"); close()
        }
        throw VoiceError("The microphone can't be opened" + (last.map { " (\($0.localizedDescription))" } ?? (unreadable ? ": its sound can't be read" : ": it gives no sound")) + ". Try another one in the settings.")
    }
    private func lost() { if !opening { onLost() } }

    @MainActor private func openCapture(_ device: AudioDeviceID?) async throws {
        close()
        let uid = device.flatMap { id in Devices.all().first { $0.id == id }?.uid }
        guard let d = device == nil ? AVCaptureDevice.default(for: .audio) : uid.flatMap({ AVCaptureDevice(uniqueID: $0) }) else {
            throw VoiceError(device == nil ? "No microphone." : "That microphone can't be used.")
        }
        turn += 1; got = 0
        let mine = turn
        let c = try Capture(d) { [weak self] f in DispatchQueue.main.async { if let self, self.turn == mine { self.got += 1; self.onFrame(f) } } }
        capture = c
        let n = NotificationCenter.default
        watch = [n.addObserver(forName: AVCaptureSession.runtimeErrorNotification, object: c.session, queue: .main) { [weak self] _ in self?.lost() },
                 n.addObserver(forName: AVCaptureDevice.wasDisconnectedNotification, object: d, queue: .main) { [weak self] _ in self?.lost() }]
        // not on the main thread: it waits for the headset. One that never answers must not leave "Hey Ghost" deaf
        // without a word, and another try would wait as long
        guard await c.run() else { throw VoiceError("The microphone does not answer. Try another one in the settings.") }
    }
    func stop() { asks += 1; opening = false; close() }
    private func close() {
        turn += 1
        watch.forEach { NotificationCenter.default.removeObserver($0) }; watch = []
        follow?(); follow = nil
        capture?.end(); capture = nil
    }
}

/// A microphone read by a capture session, which gives 16 kHz mono whatever the device does.
private final class Capture: NSObject, AVCaptureAudioDataOutputSampleBufferDelegate, @unchecked Sendable {
    let session = AVCaptureSession()
    private let control = DispatchQueue(label: "local.ghost.mic.control")       // start and end, in order
    private let sound = DispatchQueue(label: "local.ghost.mic.sound")
    private let give: ([Float]) -> Void
    private var rest: [Float] = []              // the sound queue's own
    private var chunker: Chunker?               // the sound queue's own: the device's own format, converted here
    static var native = ProcessInfo.processInfo.environment["GHOST_MIC"] == "native"

    init(_ device: AVCaptureDevice, give: @escaping ([Float]) -> Void) throws {
        self.give = give
        super.init()
        let input = try AVCaptureDeviceInput(device: device), out = AVCaptureAudioDataOutput()
        if !Capture.native { out.audioSettings = [AVFormatIDKey: kAudioFormatLinearPCM, AVSampleRateKey: Mic.rate, AVNumberOfChannelsKey: 1, AVLinearPCMBitDepthKey: 32,
                             AVLinearPCMIsFloatKey: true, AVLinearPCMIsBigEndianKey: false, AVLinearPCMIsNonInterleaved: false] }
        guard session.canAddInput(input), session.canAddOutput(out) else { throw VoiceError("That microphone can't be used.") }
        session.addInput(input); session.addOutput(out)
        out.setSampleBufferDelegate(self, queue: sound)
    }
    /// False when the device did not start within six seconds.
    func run() async -> Bool {
        await withCheckedContinuation { c in
            let once = Once()
            control.async { self.session.startRunning(); if once.take() { c.resume(returning: true) } }
            DispatchQueue.global().asyncAfter(deadline: .now() + 6) { if once.take() { c.resume(returning: false) } }
        }
    }
    private final class Once: @unchecked Sendable {
        private let lock = NSLock(); private var taken = false
        func take() -> Bool { lock.lock(); defer { lock.unlock() }; if taken { return false }; taken = true; return true }
    }
    /// Buffers in a format that was not asked for: a microphone that "gives no sound" for that reason says so.
    var refused: Int { lock.lock(); defer { lock.unlock() }; return odd }
    private let lock = NSLock(); private var odd = 0
    func end() { control.async { self.session.stopRunning() } }

    func captureOutput(_ output: AVCaptureOutput, didOutput buf: CMSampleBuffer, from connection: AVCaptureConnection) {
        if Capture.native {
            guard let d = CMSampleBufferGetFormatDescription(buf) else { return }
            let format = AVAudioFormat(cmAudioFormatDescription: d), n = CMSampleBufferGetNumSamples(buf)
            guard n > 0, let pcm = AVAudioPCMBuffer(pcmFormat: format, frameCapacity: AVAudioFrameCount(n)) else { return }
            pcm.frameLength = AVAudioFrameCount(n)
            guard CMSampleBufferCopyPCMDataIntoAudioBufferList(buf, at: 0, frameCount: Int32(n), into: pcm.mutableAudioBufferList) == noErr else { return }
            if chunker?.from != format { chunker = Chunker(from: format) }
            for f in chunker?.take(pcm) ?? [] { give(f) }
            return
        }
        guard let d = CMSampleBufferGetFormatDescription(buf), let f = CMAudioFormatDescriptionGetStreamBasicDescription(d)?.pointee,
              f.mFormatID == kAudioFormatLinearPCM, f.mFormatFlags & kAudioFormatFlagIsFloat != 0, f.mBitsPerChannel == 32,
              f.mChannelsPerFrame == 1, f.mSampleRate == Mic.rate, let block = CMSampleBufferGetDataBuffer(buf) else { lock.lock(); odd += 1; lock.unlock(); return }
        let n = CMSampleBufferGetNumSamples(buf), bytes = n * MemoryLayout<Float>.size
        guard n > 0, CMBlockBufferGetDataLength(block) >= bytes else { return }
        var s = [Float](repeating: 0, count: n)
        guard s.withUnsafeMutableBytes({ CMBlockBufferCopyDataBytes(block, atOffset: 0, dataLength: bytes, destination: $0.baseAddress!) }) == kCMBlockBufferNoErr else { return }
        rest += s
        while rest.count >= Mic.frame { give(Array(rest[..<Mic.frame])); rest.removeFirst(Mic.frame) }
    }
}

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
    private(set) var clips = 0                     // how many were begun
    /// For the check that runs without a loudspeaker: every clip takes its time and nothing is heard.
    var dry = false
    private var turn = 0                           // a clip that ends after a stop belongs to an older number
    private var watch: NSObjectProtocol?
    /// The loudspeaker is given back this long after the last sound: held open, it costs power and keeps the Mac awake.
    var restsAfter = 10.0
    private var resting: Task<Void, Never>?
    var running: Bool { engine.isRunning }
    private func rest() {
        resting?.cancel()
        resting = Task { [weak self] in
            try? await Task.sleep(for: .seconds(self?.restsAfter ?? 0))
            if !Task.isCancelled, let self, !self.busy, self.engine.isRunning { self.rebuild() }        // (an engine only stopped and started again plays nothing)
        }
    }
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
        resting?.cancel()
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
    /// For the self-test: a clip that is there already.
    func play(_ clip: AVAudioPCMBuffer) { queue.append((clip, "")); next() }
    private func next() {
        guard !playing, !queue.isEmpty else { return }
        let (clip, text) = queue.removeFirst()
        if !dry, let w = wired, w != clip.format { rebuild() }        // (a tone came first, or the service changed its rate)
        if !dry, !ready(clip.format) {
            if device != nil { broken = device; device = nil; rebuild(); if ready(clip.format) { onTrouble("The chosen speaker does not work: reading on the Mac's own.") } }
            if !engine.isRunning || wired != clip.format { queue = []; rebuild(); onTrouble("No loudspeaker could be used."); onChange(); return }
        }
        playing = true; current = text; clips += 1; aloud = Array((aloud + [text]).suffix(3))
        let mine = turn
        if dry {
            meter.take(clip)
            Task { try? await Task.sleep(for: .seconds(Double(clip.frameLength) / clip.format.sampleRate)); guard turn == mine else { return }; playing = false; current = ""; next(); onChange() }
            onChange(); return
        }
        player.scheduleBuffer(clip, completionCallbackType: .dataPlayedBack) { [weak self] _ in
            DispatchQueue.main.async { guard let self, self.turn == mine else { return }; self.playing = false; self.current = ""; self.next(); if !self.busy { self.rest() }; self.onChange() }
        }
        if !held { player.play() }
        onChange()
    }
    /// Nothing more of this reply is heard.
    func stop() {
        turn += 1; queue = []; playing = false; current = ""; aloud = []; held = false
        if wired != nil { player.stop(); rest() }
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
        defer { rest() }
        guard !dry, ready(wired ?? Speaker.clipFormat), let b = Speaker.tone(up ? [660, 990] : [660, 440]) else { return }
        tones.scheduleBuffer(b, at: nil, options: .interrupts); tones.play()
    }
    /// A spoken request came to nothing: three quiet falling notes.
    func fell() {
        defer { rest() }
        guard !dry, ready(wired ?? Speaker.clipFormat), let b = Speaker.tone([440, 349, 262], loud: 0.05) else { return }
        tones.scheduleBuffer(b, at: nil, options: .interrupts); tones.play()
    }
    nonisolated static func tone(_ notes: [Double], loud: Double = 0.07) -> AVAudioPCMBuffer? {
        let rate = toneFormat.sampleRate, n = Int(rate * (0.18 + 0.09 * Double(notes.count)))
        guard let b = AVAudioPCMBuffer(pcmFormat: toneFormat, frameCapacity: AVAudioFrameCount(n)), let p = b.floatChannelData?[0] else { return nil }
        b.frameLength = AVAudioFrameCount(n)
        for i in 0..<n {
            let t = Double(i) / rate
            let env = t < 0.02 ? t / 0.02 : exp(-(t - 0.02) * 16)
            var s = 0.0
            for (k, f) in notes.enumerated() where t >= Double(k) * 0.09 { s += sin(2 * .pi * f * t) }
            p[i] = Float(loud * env * s)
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
