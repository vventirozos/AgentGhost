import AVFoundation

/// `open -n "Ghost AI.app" --args --check-mic /full/path/report.txt [uid]` (an app started by `open` runs in `/`): opens the microphone of the settings (or that one) twice, for two seconds
/// each, and writes what came. Only a Mac with the permission and the real device can show this (a wireless headset
/// changes its format as it opens). It writes numbers, never sound.
@MainActor
enum MicCheck {
    static func run(_ path: String, uid given: String? = nil) async {
        var lines: [String] = []
        func note(_ name: String, _ ok: Bool, _ more: String = "") { lines.append("\(ok ? "ok  " : "FAIL") \(name) \(more)") }
        defer { try? (lines.joined(separator: "\n") + "\n").write(toFile: path, atomically: true, encoding: .utf8) }
        // how each output is taken by "Automatic": only a real Mac has the real devices
        for d in Devices.all() where d.outputs > 0 { note("output", true, d.name + (Devices.loud(d.id) ? ": speakers" : ": headphones") + (Devices.system(input: false) == d.id ? " (in use by the Mac)" : "")) }
        guard await Mic.allowed() else { note("permission", false); return }
        let uid = given ?? Settings.micUID
        let all = Devices.all(), chosen = Devices.chosen(uid, input: true, among: all)
        if given != nil, chosen == nil { note("microphone \(uid)", false, "is not there: " + all.filter { $0.inputs > 0 }.map(\.uid).joined(separator: ", ")); return }
        note("microphone", true, Devices.name(input: true, uid: uid, among: all) + (chosen == nil ? " (the Mac's own choice)" : " (chosen)"))
        if ProcessInfo.processInfo.environment["GHOST_MIC"] == "engine" {       // the old way, to compare
            for round in 1...4 {
                let e = AVAudioEngine(), input = e.inputNode, heard = Heard()
                if let id = chosen?.id { _ = Devices.use(id, on: input.audioUnit) }
                let from = input.outputFormat(forBus: 0)
                input.installTap(onBus: 0, bufferSize: 2048, format: nil) { buf, _ in
                    guard let c = buf.floatChannelData else { return }
                    var peak: Float = 0
                    for i in 0..<Int(buf.frameLength) { peak = max(peak, abs(c[0][i])) }
                    DispatchQueue.main.async { heard.frames += 1; heard.peak = max(heard.peak, peak); heard.live += peak > 0 ? 1 : 0 }
                }
                e.prepare()
                do { try e.start(); try? await Task.sleep(for: .seconds(2)); note("engine \(round)", heard.live > 0, "\(heard.frames) buffers, \(heard.live) with sound, loudest \(String(format: "%.6f", heard.peak)), \(Int(from.sampleRate)) Hz") }
                catch { note("engine \(round)", false, error.localizedDescription + ", \(Int(from.sampleRate)) Hz") }
                input.removeTap(onBus: 0); e.stop()
                try? await Task.sleep(for: .milliseconds(400))
            }
            return
        }
        // twice: the second opening finds the device as the first one left it
        for round in 1...2 {
            let mic = Mic(), heard = Heard()
            mic.onFrame = { f in heard.frames += 1; heard.peak = max(heard.peak, f.reduce(0) { max($0, abs($1)) }); heard.live += f.contains { $0 != 0 } ? 1 : 0 }
            do {
                try await mic.start(device: chosen?.id)
                try? await Task.sleep(for: .seconds(2))
                // 16 kHz in frames of 512 is 31 a second
                note("opening \(round)", heard.frames > 40, "\(heard.frames) frames, \(heard.live) with sound in them, loudest \(String(format: "%.6f", heard.peak)), \(mic.gives.joined(separator: " → ")), try \(mic.tries)")
            } catch { note("opening \(round)", false, error.localizedDescription + " " + mic.gives.joined(separator: " → ")) }
            mic.stop()
            try? await Task.sleep(for: .milliseconds(1500))
        }
    }
    private final class Heard { var frames = 0; var live = 0; var peak: Float = 0 }
}
