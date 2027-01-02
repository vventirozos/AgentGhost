import AppKit
import Combine
import JavaScriptCore

/// The web interface's side of a spoken conversation: speech to text, text to speech, and ordinary requests in a
/// conversation the dashboard shows too. Unlike a screen question, these are remembered by the agent like any other.
enum VoiceWire {
    private static let net = URLSession(configuration: Wire.plain, delegate: Wire.NoRedirect(), delegateQueue: nil)
    /// What the web server calls this app's voice among the windows on a conversation.
    static let client = "app-" + UUID().uuidString
    static func request(_ base: URL, _ path: String, key: String, json: [String: Any]? = nil, timeout: TimeInterval = 30) -> URLRequest {
        var r = URLRequest(url: base.appendingPathComponent(path), timeoutInterval: timeout)
        r.setValue(key, forHTTPHeaderField: "X-Ghost-Key"); r.setValue(client, forHTTPHeaderField: "X-Ghost-Client")
        if let o = ProcessInfo.processInfo.environment["GHOST_SCREEN_ORIGIN"] { r.setValue(o, forHTTPHeaderField: "X-Ghost-Origin") }
        if let json { r.httpMethod = "POST"; r.setValue("application/json", forHTTPHeaderField: "Content-Type"); r.httpBody = try? JSONSerialization.data(withJSONObject: json) }
        return r
    }
    static func checked(_ r: URLRequest) async throws -> Data {
        let (d, resp) = try await net.data(for: r)
        let code = (resp as? HTTPURLResponse)?.statusCode ?? 0
        guard code == 200 else {
            let o = (try? JSONSerialization.jsonObject(with: d)) as? [String: Any]
            let m = (o?["error"] as? [String: Any])?["message"] as? String ?? o?["error"] as? String ?? o?["detail"] as? String
            throw VoiceError(code == 401 || code == 403 ? "The agent refused the key. Check it in Settings." : m ?? "The agent answered with error \(code).")
        }
        return d
    }
    /// What was said in this clip, and whether the speaker seems to have finished.
    static func hear(_ wav: Data, base: URL, key: String) async throws -> (text: String, ended: Bool) {
        var r = request(base, "api/stt", key: key, timeout: 20)
        let mark = "ghost-" + UUID().uuidString
        r.httpMethod = "POST"; r.setValue("multipart/form-data; boundary=\(mark)", forHTTPHeaderField: "Content-Type")
        var b = Data()
        b.append(Data("--\(mark)\r\nContent-Disposition: form-data; name=\"turn\"\r\n\r\n1\r\n".utf8))
        b.append(Data("--\(mark)\r\nContent-Disposition: form-data; name=\"file\"; filename=\"voice.wav\"\r\nContent-Type: audio/wav\r\n\r\n".utf8))
        b.append(wav); b.append(Data("\r\n--\(mark)--\r\n".utf8))
        r.httpBody = b
        let answer = try await checked(r)                    // (inside the `try?` below its error would be lost)
        let o = (try? JSONSerialization.jsonObject(with: answer)) as? [String: Any]
        return (o?["text"] as? String ?? "", o?["ended"] as? Bool ?? false)
    }
    static func say(_ text: String, base: URL, key: String) async throws -> Data {
        try await checked(request(base, "api/tts", key: key, json: ["text": text], timeout: 60))
    }
    /// A message for the request that runs. The agent says what it did with it: "queue" means "ask it afterwards".
    /// "status": it was a question about the work ("how is it going?"), and the answer is here.
    static func add(_ text: String, session: String, base: URL, key: String) async throws -> (path: String, reply: String) {
        taken(try await checked(request(base, "api/turn/inbox", key: key, json: ["session_id": session, "text": text], timeout: 35)))
    }
    static func taken(_ body: Data) -> (path: String, reply: String) {
        let o = (try? JSONSerialization.jsonObject(with: body)) as? [String: Any], path = o?["path"] as? String ?? ""
        let r = (o?["reply"] as? String ?? "").trimmingCharacters(in: .whitespacesAndNewlines)
        return (path, path == "status" ? (r.isEmpty ? "Still working." : r) : "")
    }
    /// The request that stops a running one. The interface knows it by the task id it gave in the reply's header
    /// (`X-Task-ID`); the id in the stream's lines is the agent's own, shorter one, and the task route answers 404 to
    /// it: the reading stopped and the agent worked on. Without a task id the agent's id goes to the route that takes it.
    static func cancelRequest(task: String, turn: String, base: URL, key: String) -> URLRequest? {
        // (an id is letters, digits and dashes. It is not percent-encoded here: the path is encoded once more when the
        // address is built, and a dash sent as %252D is another id that nobody knows)
        if !task.isEmpty, task.allSatisfy({ $0.isASCII && ($0.isLetter || $0.isNumber || $0 == "-" || $0 == "_") }) { return request(base, "api/chat/cancel/\(task)", key: key, json: [:], timeout: 15) }
        return turn.isEmpty ? nil : request(base, "api/turn/cancel", key: key, json: ["request_id": turn], timeout: 15)
    }
    /// Did the answer to a stop say that the agent stopped? The interface answers 200 also when the agent refused
    /// (its verdict is under `agent`), and 404 when the request had just finished: that one is as good as stopped.
    static func stopped(code: Int, body: Data) -> Bool {
        let o = (try? JSONSerialization.jsonObject(with: body)) as? [String: Any]
        if code == 404 { return (o?["error"] as? String ?? (o?["error"] as? [String: Any])?["message"] as? String ?? o?["detail"] as? String) == "not_found_or_done" }
        guard code == 200 else { return false }
        if let a = o?["agent"] as? [String: Any] { return a["cancelled"] as? Bool == true }
        return o?["cancelled"] as? Bool ?? true            // (the turn route answers with the verdict itself)
    }
    /// False when the agent was not stopped (no id, or it refused).
    @discardableResult static func cancel(task: String, turn: String, base: URL, key: String) async -> Bool {
        guard let r = cancelRequest(task: task, turn: turn, base: base, key: key), let (d, resp) = try? await net.data(for: r) else { return false }
        return stopped(code: (resp as? HTTPURLResponse)?.statusCode ?? 0, body: d)
    }

    /// The request that says a reply arrived here whole: without it the interface sends a "reply ready" push.
    static func ackRequest(task: String, base: URL, key: String) -> URLRequest? {
        guard !task.isEmpty, task.allSatisfy({ $0.isASCII && ($0.isLetter || $0.isNumber || $0 == "-" || $0 == "_") }) else { return nil }
        return request(base, "api/chat/ack/\(task)", key: key, json: [:], timeout: 10)
    }
    /// (not waited for: the reply is already here)
    static func ack(task: String, base: URL, key: String) {
        if let r = ackRequest(task: task, base: base, key: key) { Task { _ = try? await net.data(for: r) } }
    }

    /// What the agent accepted for a request and never read: to be asked as a request of its own.
    static func leftovers(session: String, base: URL, key: String) async -> [String] {
        let d = try? await checked(request(base, "api/turn/inbox/leftovers", key: key, json: ["session_id": session], timeout: 15))
        return ((d.flatMap { try? JSONSerialization.jsonObject(with: $0) } as? [String: Any])?["messages"] as? [String]) ?? []
    }
    /// Does the interface answer, with this key?
    static func reachable(base: URL, key: String) async -> Bool { (try? await checked(request(base, "api/health", key: key, timeout: 8))) != nil }
    /// The dashboard's address with the key in it, as its first visit needs it.
    /// The current conversation: the one every window shows. `own` becomes it when there is none yet, or when it is a
    /// new one (`move`). nil: the server refused, because a request runs in the current one.
    static func current(_ own: String, move: Bool, base: URL, key: String) async -> String? {
        do {
            let (d, resp) = try await net.data(for: request(base, "api/live/current", key: key, json: ["session_id": own, "only_if_unset": !move], timeout: 10))
            return told(code: (resp as? HTTPURLResponse)?.statusCode ?? 0, body: d, own: own)
        } catch { return own }
    }
    static func told(code: Int, body: Data, own: String) -> String? {
        if code == 409 { return nil }
        let id = ((try? JSONSerialization.jsonObject(with: body)) as? [String: Any])?["current"] as? String ?? ""
        return code == 200 && PageWord.name(id) ? id : own      // a server without the shared conversation: the voice has its own, as before
    }
    static func dashboard(base: URL, key: String, view: PageKind) -> URL? {
        var c = URLComponents(url: base.appendingPathComponent("dash"), resolvingAgainstBaseURL: false)
        c?.queryItems = [URLQueryItem(name: "key", value: key), URLQueryItem(name: "view", value: view.rawValue)]
        return c?.url
    }

    enum Event: Equatable { case task(String), id(String), text(String), retract, step(String), failed(String), finished, unparsed, taken, stopped }
    /// One line of the interface's reply stream. A line may carry the request's id and a piece of text at once.
    static func parse(_ line: String) -> [Event] {
        guard line.hasPrefix("data:") else { return [] }
        let data = line.dropFirst(5).trimmingCharacters(in: .whitespacesAndNewlines)
        if data == "[DONE]" { return [.finished] }
        guard let o = try? JSONSerialization.jsonObject(with: Data(data.utf8)) as? [String: Any] else { return [] }
        var out: [Event] = []
        if let id = o["id"] as? String, !id.isEmpty { out.append(.id(id.hasPrefix("chatcmpl-") ? String(id.dropFirst(9)) : id)) }
        if let g = o["ghost"] as? [String: Any] {
            if g["retract"] as? Bool == true { return out + [.retract] }
            if g["reasoning_unparsed"] != nil { return out + [.unparsed] }
            if g["stopped"] as? Bool == true { return out + [.stopped] }
            if g["usage"] != nil { return out }
            if let p = g["progress"] as? [String: Any] {
                return out + (p["gone"] as? Bool == true ? [.step("")] : (p["label"] as? String).map { [.step($0)] } ?? [])
            }
        }
        let t = ((o["choices"] as? [[String: Any]])?.first?["delta"] as? [String: Any])?["content"] as? String ?? (o["message"] as? [String: Any])?["content"] as? String
        if (t ?? "").isEmpty, let e = o["error"], !(e is NSNull) { return out + [.failed((e as? [String: Any])?["message"] as? String ?? "\(e)")] }
        if let t, !t.isEmpty { out.append(.text(t)) }
        return out
    }
    static func chat(_ messages: [[String: String]], session: String, base: URL, key: String, on event: @escaping @MainActor (Event) -> Void) async {
        var r = request(base, "api/chat", key: key, json: ["messages": messages, "session_id": session, "stream": true], timeout: 120)
        r.setValue("900", forHTTPHeaderField: "X-Ghost-Client-Timeout")
        do {
            let (bytes, resp) = try await net.bytes(for: r)
            let code = (resp as? HTTPURLResponse)?.statusCode ?? 0
            if code == 409 { await event(.taken); return }       // another window asked first: nothing was sent
            guard code == 200 else { await event(.failed(code == 401 || code == 403 ? "The agent refused the key. Check it in Settings." : "The agent answered with error \(code).")); return }
            let task = (resp as? HTTPURLResponse)?.value(forHTTPHeaderField: "X-Task-ID") ?? ""
            if !task.isEmpty { await event(.task(task)) }
            var buf: [UInt8] = [], failed = false, stopped = false
            func line() async -> Bool {                              // true: the stream is over
                defer { buf.removeAll(keepingCapacity: true) }
                for e in parse(String(decoding: buf, as: UTF8.self)) {
                    if case .text = e, failed { continue }           // after an error the agent repeats it as text: not a reply
                    await event(e)
                    if case .failed = e { failed = true }
                    if e == .stopped { stopped = true; return true }      // in another window: no reply was received
                    if e == .finished { return true }
                }
                return false
            }
            // only the agent's own end is a reply received: a stream that broke, or was stopped, is not acknowledged
            for try await b in bytes { if b != 10 { buf.append(b) } else if await line() { if !stopped { ack(task: task, base: base, key: key) }; return } }
            if await line() { if !stopped { ack(task: task, base: base, key: key) }; return }
            await event(failed ? .finished : .failed("The reply was cut off."))
        } catch is CancellationError { await event(.finished) }
        catch let e as URLError where e.code == .cancelled { await event(.finished) }
        catch { await event(.failed("Can't reach the agent: \(error.localizedDescription)")) }
    }
}

/// The listening rules, the same file the dashboard runs, in JavaScriptCore. Everything here happens on the main thread.
@MainActor
final class Rules {
    let context = JSContext()!
    private(set) var voice: JSValue?
    private(set) var problem = ""

    init?(host: [String: Any]) {
        guard let url = Bundle.main.url(forResource: "voice-rules", withExtension: "js") ?? Rules.beside(), let text = try? String(contentsOf: url, encoding: .utf8) else { return nil }
        context.exceptionHandler = { [weak self] _, e in
            let m = "listening rules: " + (e?.toString() ?? "?")
            MainActor.assumeIsolated { self?.problem = m }
            FileHandle.standardError.write(Data((m + "\n").utf8))
        }
        context.evaluateScript(text)
        let h = JSValue(newObjectIn: context)!
        for (k, v) in host { h.setObject(v, forKeyedSubscript: k as NSString) }
        voice = context.objectForKeyedSubscript("createVoice")?.call(withArguments: [h])
        guard voice?.isObject == true else { return nil }
    }
    /// For the self-test, which runs outside an app bundle: `GHOST_AI_RULES` names the file.
    private static func beside() -> URL? { ProcessInfo.processInfo.environment["GHOST_AI_RULES"].map { URL(fileURLWithPath: $0) } }

    @discardableResult func call(_ name: String, _ args: Any...) -> JSValue? { voice?.invokeMethod(name, withArguments: args) }
    func frame(_ f: [Float]) {
        let n = f.count * MemoryLayout<Float>.size
        let p = UnsafeMutableRawPointer.allocate(byteCount: n, alignment: MemoryLayout<Float>.alignment)
        f.withUnsafeBytes { p.copyMemory(from: $0.baseAddress!, byteCount: n) }
        guard let a = JSObjectMakeTypedArrayWithBytesNoCopy(context.jsGlobalContextRef, kJSTypedArrayTypeFloat32Array, p, n, { b, _ in b?.deallocate() }, nil, nil),
              let v = JSValue(jsValueRef: a, in: context) else { p.deallocate(); return }
        call("frame", v, Mic.rate)
    }
    /// The bytes of a `Uint8Array`.
    func bytes(_ v: JSValue) -> Data {
        guard let o = v.jsValueRef, let p = JSObjectGetTypedArrayBytesPtr(context.jsGlobalContextRef, o, nil) else { return Data() }
        return Data(bytes: p + JSObjectGetTypedArrayByteOffset(context.jsGlobalContextRef, o, nil), count: JSObjectGetTypedArrayByteLength(context.jsGlobalContextRef, o, nil))
    }
    /// What of a reply is read aloud, sentence by sentence: the dashboard's own rule.
    /// A reply without the model's own tags, as the dashboard reads a held one.
    func clean(_ t: String) -> String { context.objectForKeyedSubscript("_stripInternalTags")?.call(withArguments: [t])?.toString() ?? t }
    func speech(_ buffer: String, first: Bool, final: Bool) -> (chunks: [String], rest: String, first: Bool) {
        if final { return ((context.objectForKeyedSubscript("_speechChunks")?.call(withArguments: [buffer, first])?.toArray() as? [String]) ?? [], "", true) }
        guard let r = context.objectForKeyedSubscript("_speechLive")?.call(withArguments: [buffer, first]), r.isObject else { return ([], buffer, first) }
        return ((r.objectForKeyedSubscript("chunks")?.toArray() as? [String]) ?? [], r.objectForKeyedSubscript("rest")?.toString() ?? "", r.objectForKeyedSubscript("firstSaid")?.toBool() ?? first)
    }
}

/// How loud it is, for the two small views that show it.
@MainActor
final class Sound: ObservableObject {
    @Published private(set) var level = 0.0
    @Published var trail = [Double](repeating: 0, count: 22)      // the last levels of whoever makes a sound, for the wave
    func meter(_ l: Double) { if l != level { level = l } }
    /// nil: no wave is shown. The next one begins flat.
    func wave(_ l: Double?) {
        if let l { trail.removeFirst(); trail.append(l) } else if trail.contains(where: { $0 != 0 }) { trail = [Double](repeating: 0, count: trail.count) }
    }
}

/// A spoken conversation with the agent: the microphone, the rules, the requests and the voice.
@MainActor
final class Voice: ObservableObject {
    enum State: String { case off, waiting, listening, hearing }
    @Published private(set) var state = State.off
    @Published private(set) var working = false
    @Published private(set) var speaking = false
    @Published private(set) var said = ""               // the request that was heard
    @Published private(set) var reply = ""              // what Ghost says now: the sentence being read, or the last words written
    @Published private(set) var step = ""               // what the agent is doing
    @Published var note = ""
    @Published private(set) var answer = ""             // the whole reply so far, for reading it in writing
    /// The bar is opened to the whole reply. It stays until it is closed.
    @Published var open = false { didSet { if open != oldValue { if open { away = false; onSeen() } else { pinned = false; mini = false }; idleSince = nil; refresh() } } }
    /// Minimized: only the controls and the cloud, small enough for a corner. It stays there until it is closed.
    @Published var mini = false { didSet { if mini, !open { mini = false }; if mini != oldValue { if mini { pinned = true }; onMini() } } }
    var onMini: () -> Void = {}
    /// It stays until it is closed, however quiet it is: opened by the owner, or pinned.
    @Published var pinned = false { didSet { if pinned != oldValue { idleSince = nil } } }
    /// Closed while Ghost works: the request goes on, nothing of it shows or is read, and its reply only marks the ghost in the menu bar.
    @Published private(set) var away = false
    var onUnread: () -> Void = {}, onSeen: () -> Void = {}, onFocus: () -> Void = {}
    /// Why the last request has no whole reply: it can be asked again. "" after the next one.
    @Published private(set) var failed = ""
    private var asked = ""                              // the last request as it went out
    /// Files for the next message, and an answer about the screen that goes along with it into the remembered conversation.
    let tray = FileChat()
    @Published private(set) var carried: Turn?
    @Published private(set) var uploading = false
    private var sendingFiles: Task<Void, Never>?, trayChanged: AnyCancellable?
    @Published private(set) var recent = false          // a reply just ended: the bar stays a while, to be clicked
    /// Is the pointer on the bar? It does not go away under it. (Asked each time: a bar that appears under a resting
    /// pointer gets no hover event.)
    var pointerOnBar: () -> Bool = { false }
    struct Turn: Identifiable { let id = UUID(); let said: String; let answer: String }
    /// Earlier requests of this conversation with their replies, for the written view.
    @Published private(set) var past: [Turn] = []
    /// Something else is read aloud (an answer about the screen), or words are taken for the question box: the bar
    /// has no reply of its own to open then.
    @Published private(set) var aside = false
    var onState: () -> Void = {}
    var following = true                                // the written reply keeps to its end while the reader is there
    private var dictateOff: Date?, calmSince: Date?
    private var idleSince: Date?
    private var shown = false                           // what the app was last told about `active`
    static let stays: TimeInterval = 12, staysOpen: TimeInterval = 45
    /// A long reply stays for as long as it takes to read it slowly.
    static func stays(_ text: String) -> TimeInterval { min(600, max(staysOpen, Double(text.count) / 10)) }
    @Published private(set) var left: Double?           // of the time to answer without the phrase, 1 to 0
    /// Ten times a second these change. Nothing here is @Published: every window would be drawn again each time (that was
    /// 15 % of a processor core, all day, while Ghost only waited for "Hey Ghost"). What shows them watches `sound`.
    private(set) var level = 0.0                        // the microphone, 0 to 1
    private(set) var out = 0.0                          // the voice, 0 to 1
    let sound = Sound()
    var meterSeen: () -> Bool = { false }               // the panel with the microphone's meter is on the screen
    @Published private(set) var devices: [AudioDevice] = []
    /// Words for the question box instead of a request: the next thing heard goes there, and the listening ends.
    var dictate: ((String) -> Void)?
    @Published var wake = Settings.wake { didSet { guard wake != oldValue else { return }; Settings.wake = wake; rules?.call("setWake", wake) } }
    @Published var speak = Settings.speak { didSet { Settings.speak = speak; if !speak { hush() } } }
    @Published var micUID = Settings.micUID { didSet { guard micUID != oldValue else { return }; Settings.micUID = micUID; micChanged() } }
    @Published var speakerUID = Settings.speakerUID { didSet { guard speakerUID != oldValue else { return }; Settings.speakerUID = speakerUID; loudAt = nil; speaker.use(Devices.chosen(speakerUID, input: false, among: devices)?.id, again: true) } }
    /// "auto", "headphones" or "speakers" (Settings.outputs).
    @Published var output = Settings.output { didSet { guard output != oldValue else { return }; Settings.output = output; loudAt = nil; refresh() } }
    private var loudAt: Date?, loudNow = false
    private var soundAt = Date(), sounds = false
    /// Ghost is heard through loudspeakers: the microphone hears its voice, and no rule can tell that for sure from the
    /// owner's. So while it reads nothing is listened to, and Esc (or the bar's button) is what interrupts it.
    var loud: Bool {
        if output == "speakers" { return true }
        if output == "headphones" { return false }
        if let t = loudAt, Date().timeIntervalSince(t) < 2 { return loudNow }                // asked at every frame of sound
        let id = Devices.chosen(speakerUID, input: false, among: devices)?.id ?? Devices.system(input: false)
        loudNow = id.map { Devices.loud($0) } ?? true; loudAt = Date()
        return loudNow
    }
    /// Esc is Ghost's while this is so (the app takes the key from whatever is in front): while it reads through
    /// loudspeakers, while the agent works on a spoken request, and while Ghost listens (not while it only waits for
    /// "Hey Ghost").
    var onEsc: (Bool) -> Void = { _ in }
    @Published private(set) var escOn = false
    /// Esc (operator 12-23: "Esc also cancels a request", "Esc also cancels listening"): what is being said is given
    /// up and not sent, the reading ends, and a request the agent still works on is stopped. Only after a reading
    /// through loudspeakers does Ghost listen afterwards, as before: there Esc is the way to say something else.
    func esc() {
        let busy = working
        if pageReads { onHush() }
        rules?.call("forget"); failTone = false       // also when nothing listens any more: words may still wait to be written down
        if state == .listening || state == .hearing { dictate = nil; dictating = false; rules?.call("drop") }
        interrupt()
        if busy, working, !away { cancel() }          // (nobody sees the one behind a closed window)
        refresh()
    }
    /// Esc, while Ghost reads through loudspeakers: what talking over it does with headphones.
    /// A reading asked for in the question box ("Read aloud") only ends: nobody was talking with Ghost.
    func interrupt() { guard speaking else { return }; voiced = false; if aside { hush() } else { rules?.call("interrupt") }; refresh() }
    /// Shown while there is something to see: someone is heard, Ghost works on what was said, or reads.
    var active: Bool { state == .listening || state == .hearing || !away && (working || speaking || !note.isEmpty || open || recent) }
    /// Nothing happens any more: the bar only shows what was said.
    var idle: Bool { state != .listening && state != .hearing && !working && !speaking }
    var ready: Bool { Settings.interfaceURL != nil && !Settings.key.isEmpty }
    var onActive: () -> Void = {}

    private var rules: Rules?
    private let mic = Mic()
    let speaker = Speaker()
    private var micOpen = false
    private var micOpening = 0
    /// The conversation of the last request: the one the chat window and the dashboard show too. The agent has it
    /// stored, so a request carries only what was said now.
    private(set) var session = UUID().uuidString
    var enlarge: (Large) -> Void = { _ in }
    /// The dashboard's page, once it shows the conversation: the written reply is drawn by it, with everything it can
    /// show. nil: it is not there (yet), and the app writes the text itself.
    @Published var page: Page?
    @Published var pageTall = 0.0
    /// The cloud on top of it, while it is wanted and there.
    @Published var cloud: Page?
    @Published var cloudOn = Settings.cloud { didSet { Settings.cloud = cloudOn } }
    @Published var room: CGFloat = 900                  // the height of the screen it stands on
    var onCloud: () -> Void = {}                        // a click on the cloud
    /// What the window is dragged by, from its top left: the cloud and the line under it.
    var gripAt = CGRect.zero
    var onOpen: () -> Void = {}, onAsked: (String) -> Void = { _ in }, onClear: () -> Void = {}
    private var unsent = false                          // the request still waits to go out
    private var moving: Task<Void, Never>?              // "New" is on its way to the other windows
    /// The chat window reads a reply aloud: for the listening rules that is Ghost's own voice.
    /// A reply that has begun is then not read by the app any more. One that has not is read as usual, if the page is done by then.
    var pageReads = false { didSet { if pageReads, !oldValue { if !text.isEmpty { voiced = false }; hush(page: false) }; if pageReads != oldValue { refresh() } } }
    /// Esc or a new question in the chat window: what is being read ends. A reply that is not read yet stays wanted.
    func quiet() { guard speaking else { return }; voiced = false; hush() }
    var onHush: () -> Void = {}, onStop: () -> Void = {}, onTick: () -> Void = {}
    private var job: Task<Void, Never>?
    private var orphan: (turn: Int, job: Task<Void, Never>)?      // stopped before it had a name
    private var task = "", turnID = ""                  // the running request, as the interface and as the agent name it: to stop it
    private var text = "", pending = "", first = false, read = false, lastReply = ""
    /// As on the dashboard: `voiced` — this reply is read at all; `cut` — not the rest of what is being written, until
    /// the agent's next step; `held` — the agent's thinking may be in the text, so nothing is read before the end.
    private var voiced = false, cut = false, held = false
    private var fetching = 0, voiceTurn = 0, added = 0
    private var dictating = false, micStale = false     // the dictation has begun to listen; another microphone was chosen meanwhile
    private var later: [(text: String, eyes: Bool)] = []       // said while Ghost worked and not taken into that request
    /// Answers questions about the screen. They go the private way, with a picture, and are no part of this conversation.
    var eyes: Chat?
    var unpoint: () -> Void = {}                                    // the ring of the last answer goes
    var sight: () -> String = { "Looking at the screen" }           // what it looks at, for the bar
    @Published private(set) var seeing = false          // the last request was about the screen
    private var given = "", seenAt = Date.distantPast   // of its answer: what was handed on already; when the last one ended
    static let remembers: TimeInterval = 600            // after that a question about the screen begins a new conversation
    private var clock: Timer?
    var pacing: TimeInterval { clock?.timeInterval ?? 0 }
    private var byVoice = false, failTone = false, began = 0.0      // of the last request: when it was sent, in seconds since 1970
    private var retry: Task<Void, Never>?
    private var noteTask: Task<Void, Never>?
    private var lastTick = Date()
    private var deviceWatch: NSObjectProtocol?

    init() {
        speaker.onChange = { [weak self] in self?.refresh() }
        trayChanged = tray.objectWillChange.sink { [weak self] in self?.objectWillChange.send() }
        speaker.onTrouble = { [weak self] t in self?.say(t) }
        mic.onFrame = { [weak self] f in self?.rules?.frame(f) }
        mic.onLost = { [weak self] in self?.rules?.call("micLost") }
        rules = Rules(host: host())
        if rules == nil { note = "The listening rules are missing from the app: build it again." }
        devices = Devices.all()
        speaker.use(Devices.chosen(speakerUID, input: false, among: devices)?.id)
    }

    /// Starts the clock and, when it was on, the waiting for "Hey Ghost".
    func start() {
        guard clock == nil else { return }
        run(0.1)
        if wake { rules?.call("setWake", true) }
    }
    func tick() {
        if failTone, !speaking { failTone = false; speaker.fell() }
        let now = Date(); rules?.call("tick", min(1, now.timeIntervalSince(lastTick))); lastTick = now
        refresh(); onTick()
    }
    private func refresh() {
        // with nothing going on, the bar leaves by itself: soon when it is small, later when the reply is open in it
        if idle, open || recent, !pinned {
            let now = Date()
            if idleSince == nil || pointerOnBar() || open && (!draft.isEmpty || !tray.files.isEmpty || carried != nil || typingNow()) { idleSince = now }
            if let t = idleSince, now.timeIntervalSince(t) > (open ? Voice.stays(answer) : Voice.stays) { idleSince = nil; recent = false; open = false }
        } else { idleSince = nil }
        let s = State(rawValue: rules?.call("state")?.toString() ?? "") ?? .off
        if s != state { state = s; onState() }
        let l = rules?.call("left"), newLeft = l?.isNumber == true ? l!.toDouble() : nil
        if newLeft != left { left = newLeft }
        let lv = state == .off ? 0 : min(1, (rules?.call("level")?.toDouble() ?? 0) * 8)
        if abs(lv - level) > 0.02 { level = lv }
        let o = min(1, Double(speaker.level) * 5)
        if abs(o - out) > 0.02 { out = o }
        let sp = speaker.busy || fetching > 0
        if sp != speaking { speaking = sp }
        // heard now, or about to be: a speech service that hangs (its limit is a minute) must not keep the microphone
        // deaf and Esc away from every app with nothing in the air
        if speaker.busy || !sp { soundAt = Date() }
        sounds = sp && (speaker.busy || Date().timeIntervalSince(soundAt) < 8)
        let esc = (sounds || pageReads) && loud || working && !away || s == .listening || s == .hearing
        if esc != escOn { escOn = esc; onEsc(esc) }
        let line = speaker.current
        if speaking, !line.isEmpty, line != reply { reply = line }
        sound.meter(meterSeen() ? level : 0)
        sound.wave(active && !idle ? speaking ? out : state == .hearing || state == .listening ? level : 0 : nil)
        // the dictation ended without a word (silence, Esc, the bar's button): the next request is a request again
        // (not at once: when the Talk key ends the listening, the words are still being written down)
        if dictate != nil {
            if s == .listening || s == .hearing { dictating = true; dictateOff = nil }
            else if dictating { if dictateOff == nil { dictateOff = Date() } else if Date().timeIntervalSince(dictateOff!) > 6 { dictate = nil; dictating = false; dictateOff = nil } }
        }
        if aside, !sp, dictate == nil { aside = false }
        // another microphone: once nothing has happened for a moment, so the time to answer after a reply is not lost
        if micStale, s == .waiting || s == .off, !working, !sp {
            if calmSince == nil { calmSince = Date() } else if Date().timeIntervalSince(calmSince!) > 3 { micStale = false; calmSince = nil; if micOpen { rules?.call("again", true) } }
        } else { calmSince = nil }
        if shown != active { shown = active; onActive() }
        pace()
    }
    /// Nothing listens, works or is shown: a look twice a second is enough.
    var calm: Bool { state == .off && idle && !active && !pageReads && !escOn && dictate == nil && !micStale && micOpening == 0 && !failTone && !uploading }
    private func pace() {
        let every = calm ? 0.5 : 0.1
        guard let c = clock, c.timeInterval != every else { return }
        run(every)
    }
    private func run(_ every: TimeInterval) {
        clock?.invalidate()
        let c = Timer(timeInterval: every, repeats: true) { [weak self] _ in MainActor.assumeIsolated { self?.tick() } }
        c.tolerance = every / 5; RunLoop.main.add(c, forMode: .default); clock = c
    }
    /// The question box's microphone: listen once, and hand over the words.
    func dictation(_ to: @escaping (String) -> Void) {
        if dictate != nil { dictate = nil; dictating = false; rules?.call("drop", true); refresh(); return }
        guard ready else { say("Set the dashboard's address and the key in Settings first."); return }
        hush(); dictate = to; dictating = state == .listening || state == .hearing; dictateOff = nil; aside = true
        if state != .listening && state != .hearing { rules?.call("talk") }
        refresh()
    }
    private func dictated(_ t: String) -> Bool {
        guard let d = dictate else { return false }
        dictate = nil; dictating = false; dictateOff = nil; d(t); rules?.call("drop"); refresh()
        return true
    }
    func devicesChanged() {
        devices = Devices.all()
        speaker.use(Devices.chosen(speakerUID, input: false, among: devices)?.id)
        loudAt = nil
        if output != Settings.output { output = Settings.output }      // saved in the settings window
    }
    /// Another microphone: at once while it only waits for the phrase, after the conversation otherwise.
    private func micChanged() { micStale = micOpen || micOpening > 0; refresh() }

    /// For the self-test's pictures of the bar: a moment of a conversation, made up.
    func pose(_ s: State, working w: Bool = false, speaking sp: Bool = false, said q: String = "", reply a: String = "", left l: Double? = nil, level lv: Double = 0, looks: String? = nil) {
        seeing = looks != nil; withScreen = seeing; step = looks ?? ""
        state = s; working = w; speaking = sp; said = q; reply = a; left = l; level = lv; answer = a
        sound.meter(lv)
        let seed: Double = sp ? 5 : 2
        sound.trail = (0..<22).map { (i: Int) -> Double in
            let x: Double = sin((Double(i) * 7 + seed) * 0.9), y: Double = cos((Double(i) + 2) * 0.37)
            return 0.15 + 0.8 * abs(x * y)
        }
    }

    func break_(_ why: String) { failed = why }

    /// For the check with recordings: the microphone is a file, the loudspeaker is nobody. Gives the events in order.
    var trace: [String]?
    func feed(_ f: [Float]) { rules?.frame(f) }
    func wakeForCheck() { speaker.dry = true; trace = []; rules?.call("setWake", true) }

    // MARK: what the owner does

    /// The Talk button and its key: listen now, or end the conversation.
    func talk() {
        guard ready else { say("Set the dashboard's address and the key in Settings first."); return }
        rules?.call("talk"); refresh()
    }
    /// The close button: the window goes, and with it the listening and the reading. A request goes on, and its reply waits.
    func putAway() {
        let busy = working
        stopUpload(); dictate = nil; dictating = false; failTone = false; rules?.call("forget")
        rules?.call("drop")                                 // also a microphone that is still opening
        if busy { rules?.call("stopped") } else { unpoint() }        // nobody waits for it: nothing is listened to after it
        voiced = false; hush(); away = busy; recent = false; note = ""; open = false; refresh()
    }
    /// The red button: what it names ends, and nothing else. Reading first, then a file on its way, then the request.
    func stopRun() {
        if speaking || uploading { stopNow(); return }
        rules?.call("forget"); cancel(); refresh()
    }
    /// Esc in the window: whatever happens now ends. Reading first, then listening, then the request.
    func stopNow() {
        let was = idle, listened = state == .listening || state == .hearing
        if uploading, !speaking { stopUpload(); refresh(); return }
        dictate = nil; dictating = false; failTone = false
        rules?.call("forget")
        if was { putAway(); return }                     // only the bar is left: it goes
        if speaking { voiced = false; hush() } else if listened { rules?.call("drop") } else if working { cancel() }
        note = ""; refresh()
    }
    func newConversation() { rules?.call("forget"); rules?.call("fresh"); unpoint(); eyes?.restart(); seeing = false; withScreen = false; draft = ""; failTone = false; cancel(); hush(); move(); said = ""; reply = ""; lastReply = ""; answer = ""; past = []; failed = ""; stopUpload(); tray.clear(); carried = nil; recent = false; askFocus += 1 }
    /// Every window goes to the new conversation. A request that was just stopped may still be ending there.
    private func move() {
        let new = UUID().uuidString
        session = new
        guard let base = Settings.interfaceURL, !Settings.key.isEmpty else { return }
        moving = Task {
            for _ in 0..<6 {
                if await VoiceWire.current(new, move: true, base: base, key: Settings.key) != nil { return }
                try? await Task.sleep(for: .milliseconds(500))
            }
            say("Ghost still works in the current conversation, so no new one was started.")
        }
    }
    /// "Clear": only what the window shows goes. The conversation goes on, and Ghost still knows it.
    func clearScreen() { guard !working else { return }; said = ""; answer = ""; past = []; failed = ""; recent = false; askFocus += 1; onClear(); refresh() }
    /// A typed or dictated request from elsewhere in the app, in the same conversation.
    @Published var draft = ""                           // typed under the written reply
    @Published var withScreen = false                   // and it goes with a picture of the screen, the private way
    @Published private(set) var askFocus = 0            // the field is to be typed in
    var wantsKeys = false                               // also when it only appears now
    var typingNow: () -> Bool = { false }               // the bar has the keyboard
    /// The panel's button: the written view, also with nothing in it yet, ready to be typed in.
    func show() { note = ""; away = false; open = true; mini = false; pinned = true; focus(); refresh() }
    /// It is open already, large or small: its field is to be typed in.
    func focus() { wantsKeys = true; askFocus += 1; onFocus() }
    /// The cloud, clicked: the whole conversation; the small window opens first.
    func cloudClicked() { if mini { mini = false } else { onCloud() } }
    /// The microphone beside the field. What is said goes where the eye says: with a picture of the screen, or as an ordinary request.
    func speakHere() {
        if dictate != nil || (withScreen || along) && state != .listening && state != .hearing {
            dictation { [weak self] t in DispatchQueue.main.async { guard let self else { return }; self.draft = self.draft.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty ? t : self.draft + " " + t; self.type() } }
        } else { talk() }
    }
    /// Something goes with the next message that no picture of the screen may go with.
    var along: Bool { carried != nil || !tray.files.isEmpty }
    /// The eye, switched by hand. What is being listened to began under the other sign, so it ends: no word may go another way than the window says.
    func look(_ on: Bool) { withScreen = on && !along; rules?.call("fresh"); rules?.call("drop"); refresh() }
    func attach(_ urls: [URL]) { tray.add(urls); if !tray.notice.isEmpty { say(tray.notice) }; if !tray.files.isEmpty { look(false); open = true }; askFocus += 1 }
    /// The answer about the screen goes into the conversation Ghost remembers: inside the next message, because only what is sent is kept.
    func carry() { guard seeing, !working, !answer.isEmpty else { return }; carried = Turn(said: said, answer: answer); look(false); focus() }
    func leaveOut() { carried = nil }
    static func carrying(_ t: String, _ c: Turn?) -> String { c.map { t + "\n\n(About my screen I asked: “\($0.said)” You answered: “\($0.answer)”)" } ?? t }
    /// The failed request once more, the way it went.
    func again() {
        guard !working, !failed.isEmpty, !asked.isEmpty else { return }
        dictate = nil; dictating = false; send(asked, spoken: false, eyes: seeing)
    }
    private func stopUpload() { sendingFiles?.cancel(); sendingFiles = nil; uploading = false }
    var fieldAt = CGRect.zero                           // where it is in the bar, from the top left
    private var typing = false
    func type() {
        let t = draft.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !t.isEmpty, !uploading else { return }
        guard ready, let base = Settings.interfaceURL else { say("Set the dashboard's address and the key in Settings first."); return }
        guard !tray.files.isEmpty else { go(t); return }
        uploading = true
        sendingFiles = Task {                                // what was typed stays in the field until its files are there
            await moving?.value
            let key = Settings.key, own = session, id = await VoiceWire.current(own, move: false, base: base, key: key) ?? own
            let wrong = await tray.upload(session: id, base: base, key: key) { _ in }
            guard !Task.isCancelled else { return }
            uploading = false; sendingFiles = nil
            if wrong.isEmpty { go(FileChat.compose(t, tray.taken()), plain: true) } else { say(wrong) }
        }
    }
    private func go(_ words: String, plain: Bool = false) {
        let plain = plain || carried != nil, t = Voice.carrying(words, carried)
        dictate = nil; dictating = false                // (the question box waited for spoken words: these are not for it)
        typing = true; defer { typing = false }
        let went = rules?.call("typed", t, withScreen, plain)?.toBool() ?? false
        draft = ""
        if went { note = ""; carried = nil } else { withScreen = true; say("What do you want to know about your screen?") }
        askFocus += 1; refresh()
    }
    /// What the loudspeaker says now, for the ring that goes with it: "" before the first word; nil when nothing is read.
    var reading: String? { speaking ? speaker.current : nil }
    /// The owner ended the reading.
    var silenced: Bool { speak && !voiced && !broke }
    private var broke = false                           // the speech service did not answer
    var clip: Int { speaker.clips }
    /// A sentence as the voice says it ("5 → 6" is read "5 to 6").
    func spoken(_ t: String) -> String { rules?.speech(t, first: false, final: true).chunks.joined(separator: " ") ?? t }
    /// One sentence read aloud on request (an answer about the screen).
    func readAloud(_ t: String) { hush(); reply = ""; aside = true; speakText(rules?.speech(t, first: false, final: true).chunks ?? [], always: true) }

    func say(_ t: String) {
        note = t; noteTask?.cancel()
        noteTask = Task { try? await Task.sleep(for: .seconds(t.contains("System Settings") ? 30 : 8)); if !Task.isCancelled, note == t { note = ""; refresh() } }
        refresh()
    }

    // MARK: what the rules ask for

    private func host() -> [String: Any] {
        func on(_ f: @escaping @MainActor () -> Void) -> @convention(block) () -> Void { { MainActor.assumeIsolated { f() } } }
        func flag(_ f: @escaping @MainActor () -> Bool) -> @convention(block) () -> Bool { { MainActor.assumeIsolated { f() } } }
        func word(_ f: @escaping @MainActor () -> String) -> @convention(block) () -> String { { MainActor.assumeIsolated { f() } } }
        func take(_ f: @escaping @MainActor (String) -> Void) -> @convention(block) (String) -> Void { { s in MainActor.assumeIsolated { f(s) } } }
        func asked(_ f: @escaping @MainActor (String, Bool) -> Void) -> @convention(block) (String, Bool) -> Void { { s, b in MainActor.assumeIsolated { f(s, b) } } }
        func set(_ f: @escaping @MainActor (Bool) -> Void) -> @convention(block) (Bool) -> Void { { b in MainActor.assumeIsolated { f(b) } } }
        let openMic: @convention(block) () -> JSValue = { [weak self] in MainActor.assumeIsolated { self?.promise {
            // a microphone that does not open ends a dictation: what is said later is a request again
            // (a start that a newer one replaced ends as cancelled: the dictation is the newer one's)
            do { return try await self?.openMic() ?? "" } catch { if !(error is CancellationError) { self?.dictate = nil; self?.dictating = false }; throw error }
        } ?? JSValue() } }
        let hear: @convention(block) (JSValue, Bool) -> JSValue = { [weak self] wav, _ in
            MainActor.assumeIsolated {
                guard let self, let rules = self.rules else { return JSValue() }
                let data = rules.bytes(wav)
                return self.promise {
                    guard let base = Settings.interfaceURL else { throw VoiceError("Set the dashboard's address in Settings.") }
                    let r = try await VoiceWire.hear(data, base: base, key: Settings.key)
                    return ["text": r.text, "ended": r.ended]
                }
            }
        }
        let moment: @convention(block) () -> Double = { [weak self] in MainActor.assumeIsolated { (self?.began ?? 0) * 1000 } }
        return [
            "openMic": openMic, "hear": hear,
            "closeMic": on { [weak self] in self?.mic.stop(); self?.micOpen = false },
            "speaking": flag { [weak self] in self.map { $0.speaker.busy || $0.fetching > 0 || $0.pageReads } ?? false },
            "sounding": flag { [weak self] in self.map { $0.speaker.level > 0.02 || $0.pageReads } ?? false },
            "working": flag { [weak self] in self?.working ?? false },
            "loud": flag { [weak self] in self.map { $0.loud && ($0.sounds || !$0.speaking || $0.pageReads) } ?? false },
            "wasRead": flag { [weak self] in self?.read ?? false },
            "aloud": word { [weak self] in self?.speaker.aloud.joined(separator: " ") ?? "" },
            "lastReply": word { [weak self] in self?.lastReply ?? "" },
            "began": moment, "send": asked { [weak self] t, eyes in guard let self else { return }; self.send(t, spoken: !self.typing, eyes: eyes) }, "add": asked { [weak self] t, eyes in guard let self else { return }; self.byVoice = !self.typing; self.add(t, eyes: eyes) },
            // "stop", with nothing of the voice's own: the request another window asked for, unless it is said to this reading
            "elsewhere": on { [weak self] in guard let self, !self.speaker.busy, self.fetching == 0 else { return }; self.onStop() },
            "note": take { [weak self] t in self?.say(t) },
            "cancel": on { [weak self] in self?.cancel() }, "hush": on { [weak self] in if self?.working == false { self?.voiced = false }; self?.hush() },
            "mute": on { [weak self] in guard let self, self.working, self.speaker.busy || self.fetching > 0 || !self.text.isEmpty else { return }; self.cut = true; self.pending = "" },
            "silence": on { [weak self] in self?.voiced = false; self?.pending = "" },
            "dictating": flag { [weak self] in self?.dictate != nil },
            "refused": on { [weak self] in DispatchQueue.main.async { self?.wake = false } },
            "changed": on { [weak self] in self?.refresh() },
            "retry": on { [weak self] in self?.tryAgain() },
            "pause": set { [weak self] v in self?.speaker.pause(v) }, "duck": set { [weak self] v in self?.speaker.duck(v) },
            "chime": set { [weak self] up in if self?.speak == true { self?.speaker.chime(up: up) } },
            "fell": on { [weak self] in if self?.speak == true { self?.failTone = true } },
        ]
    }
    /// A promise the rules wait for. A failure reaches them as an object with a `name` and a `message`.
    private func promise(_ work: @escaping @MainActor () async throws -> Any) -> JSValue {
        guard let c = rules?.context ?? JSContext.current() else { return JSValue() }
        return JSValue(newPromiseIn: c) { resolve, reject in
            Task { @MainActor in
                do { let v = try await work(); resolve?.call(withArguments: [v]) }
                catch { reject?.call(withArguments: [["name": (error as? VoiceError)?.refused == true ? "NotAllowedError" : "Error", "message": error.localizedDescription]]) }
            }
        }
    }
    private func openMic() async throws -> String {
        if trace != nil { micOpen = true; return "a recording" }
        guard await Mic.allowed() else { throw VoiceError("Ghost AI may not use the microphone. Switch it on in System Settings → Privacy & Security → Microphone.", refused: true) }
        devices = Devices.all()
        let d = Devices.chosen(micUID, input: true, among: devices)
        micOpening += 1                 // a headset takes seconds: a microphone chosen meanwhile must not be lost
        defer { micOpening -= 1 }
        try await mic.start(device: d?.id)
        micOpen = true
        return Devices.name(input: true, uid: micUID, among: devices)
    }
    /// After a failure, or when the microphone went away: once more in a while, as long as "Hey Ghost" is on.
    private func tryAgain() {
        retry?.cancel()
        retry = Task { try? await Task.sleep(for: .seconds(15)); if !Task.isCancelled { rules?.call("again", false) } }
    }

    // MARK: requests

    /// `follow`: asked by the app itself right after a reply (words that waited): that reply goes on being read.
    private func send(_ t: String, follow: Bool = false, spoken: Bool = true, eyes look: Bool = false) {
        if !follow, dictated(t) { return }                   // (what waited is not what is being said now)
        if look, let eyes { see(t, eyes, follow: follow, spoken: spoken); return }
        guard let base = Settings.interfaceURL, !Settings.key.isEmpty else { say("Set the dashboard's address and the key in Settings first."); return }
        trace?.append("send: " + t)
        begin(t, follow: follow, spoken: spoken); seeing = false; withScreen = false
        unsent = true
        let turn = voiceTurn, own = session
        job = Task {
            var failure = "", taken = false, waited = 0
            await moving?.value
            let id = await VoiceWire.current(own, move: false, base: base, key: Settings.key) ?? own
            guard voiceTurn == turn, !Task.isCancelled else { return }
            session = id; onAsked(id)
            repeat {
            if taken {                                   // another window asked first: this goes out after its reply
                step = "Waiting for the reply to another window"; waited += 1
                try? await Task.sleep(for: .seconds(1))
                guard voiceTurn == turn, !Task.isCancelled else { return }
            }
            taken = false
            await VoiceWire.chat([["role": "user", "content": t]], session: id, base: base, key: Settings.key) { e in
                // stopped before the interface had named the request: its name arrives here, and the stop goes out now
                if case .task(let i) = e, let o = self.orphan, o.turn == turn { self.orphan = nil; o.job.cancel(); Task { await VoiceWire.cancel(task: i, turn: "", base: base, key: Settings.key) }; return }
                guard self.voiceTurn == turn, self.session == id else { return }
                if e != .taken { self.unsent = false }
                switch e {
                case .task(let i): self.task = i
                case .id(let i): self.turnID = i
                case .text(let s): self.text += s; self.step = ""; if !self.held { self.answer = self.text }; self.heard(s)
                case .retract: self.text = ""; self.answer = ""; self.pending = ""; self.first = false; self.held = false; self.cut = false; self.hush()
                case .step(let s): self.step = s; self.cut = false
                case .unparsed: self.held = true
                case .taken: taken = true; self.unsent = true
                case .stopped: let unseen = self.away; self.dropped(); self.hush(); if !unseen { self.say("Stopped.") }      // in another window
                case .failed(let m): failure = m
                case .finished: break
                }
            }
            } while taken && waited < 900
            if taken { failure = "Another window is still waiting for its reply, so this was not sent." }
            guard voiceTurn == turn, session == id else { return }
            finish(failure)
        }
        refresh()
    }
    /// What every request begins with: the bar and the reading start over.
    private func begin(_ t: String, follow: Bool, spoken: Bool) {
        unpoint(); Remote.forget()
        if !follow { hush() }
        if !said.isEmpty, !answer.isEmpty { past.append(Turn(said: said, answer: answer)); if past.count > 12 { past.removeFirst() } }
        if !follow { away = false }
        asked = t; failed = ""
        aside = false; byVoice = spoken; failTone = false; began = Date().timeIntervalSince1970
        working = true; said = t; reply = ""; step = ""; text = ""; pending = ""; first = false; read = false; task = ""; turnID = ""; note = ""
        voiced = speak && !away; broke = false; cut = false; held = false; added = 0; answer = ""; recent = false
    }
    /// A question about the screen: the question box's way, private, with a picture of now, and the answer read aloud.
    private func see(_ t: String, _ eyes: Chat, follow: Bool, spoken: Bool) {
        guard eyes.ready else { say("Set the agent's address and the key in Settings first."); return }
        trace?.append("look: " + t)
        begin(t, follow: follow, spoken: spoken); seeing = true; withScreen = !along; given = ""; step = sight()
        let turn = voiceTurn
        job = Task {
            for _ in 0..<60 where eyes.working { try? await Task.sleep(for: .milliseconds(50)) }       // one that was stopped is still ending
            guard voiceTurn == turn, !Task.isCancelled else { return }
            guard !eyes.working else { finish("The last question about the screen has not ended yet. Ask again."); return }
            if Date().timeIntervalSince(seenAt) > Voice.remembers { eyes.restart() }
            var refused = ""
            eyes.ask(t, short: spoken || speak) { [weak self] h in
                guard let self, self.voiceTurn == turn else { return }
                switch h {
                case .text(let whole): self.step = ""; self.take(whole)
                case .retract: self.text = ""; self.answer = ""; self.given = ""; self.pending = ""; self.first = false; self.cut = false; self.hush()
                case .step(let s): self.step = s; self.cut = false
                case .refused(let why, let aloud): refused = aloud; self.say(why)
                case .ended(let whole, let error):
                    self.seenAt = Date()
                    if !refused.isEmpty { self.refuse(refused) } else { if error.isEmpty { self.take(whole) }; self.finish(error) }
                }
            }
        }
        refresh()
    }
    /// All of the answer so far. Only what is new goes to the voice; the line for the ring was taken out before.
    private func take(_ whole: String) {
        guard whole.hasPrefix(given) else { return }
        let new = String(whole.dropFirst(given.count))
        given = whole; text = whole; answer = whole
        if !new.isEmpty { heard(new) }
    }
    /// There is no picture: the reason is said, for somebody who does not look at the bar.
    private func refuse(_ aloud: String) {
        let why = note
        text = ""
        speakText(rules?.speech(aloud, first: false, final: true).chunks ?? [])
        finish(why); failTone = false
    }
    /// A piece of the reply as it is written: whole sentences go to the voice.
    private func heard(_ piece: String) {
        if !speaking { reply = String(text.suffix(160)) }
        guard speak, voiced, !cut, !held, let rules else { return }
        pending += piece
        let s = rules.speech(pending, first: first, final: false)
        pending = s.rest; first = s.first
        speakText(s.chunks)
    }
    private func finish(_ failure: String) {
        let answer = text.trimmingCharacters(in: .whitespacesAndNewlines)
        if speak, voiced, !cut, failure.isEmpty, let rules {
            // a held reply is read whole at the end, when it is known to be only the answer
            if held { speakText(rules.speech(rules.clean(answer), first: false, final: true).chunks) }
            else if !pending.isEmpty { speakText(rules.speech(pending, first: first, final: true).chunks) }
        }
        pending = ""
        self.answer = rules?.clean(answer).trimmingCharacters(in: .whitespacesAndNewlines) ?? answer
        // the reply stays to be clicked and read; one that is not read aloud is shown in writing at once
        if !answer.isEmpty {
            if !away, !(speak && voiced) || Media.toSee(self.answer) { open = true }
            recent = !away
        }
        if !answer.isEmpty { lastReply = answer } else if seeing { lastReply = "" }
        trace?.append(failure.isEmpty ? "answer: " + answer : "failed: " + failure)
        if speak, byVoice, !away, !failure.isEmpty || answer.isEmpty { failTone = true }      // the clock sounds it, when nothing is read any more
        failed = !failure.isEmpty ? failure : answer.isEmpty && !Task.isCancelled ? "The agent sent no answer." : ""
        if !failed.isEmpty { say(failed); if !away { open = true } }      // it stays there, with "Try again"
        working = false; unsent = false; step = ""; job = nil; task = ""; turnID = ""
        let unread = added > 0; added = 0
        if let kind = later.first?.eyes {             // in the order it was said; what goes the same way goes together
            let now = later.prefix { $0.eyes == kind }.map(\.text); later.removeFirst(now.count)
            send(now.joined(separator: "\n"), follow: true, spoken: byVoice, eyes: kind)
        }
        let unseen = away
        if away, !working { away = false; note = ""; recent = false; onUnread() }
        if unread, let base = Settings.interfaceURL {              // said meanwhile, accepted, and never read by the agent
            let id = session, turn = voiceTurn
            Task {
                let left = await VoiceWire.leftovers(session: id, base: base, key: Settings.key)
                guard !left.isEmpty, session == id, voiceTurn == turn else { return }
                if unseen, !active { away = true }              // the window was closed: this one goes on behind it too
                if working { later += left.map { ($0, false) } } else { send(left.joined(separator: "\n"), follow: true, spoken: byVoice) }
            }
        }
        refresh()
    }
    private func add(_ t: String, eyes look: Bool = false) {
        if dictated(t) { return }
        // the agent can not take it into what it does now: a picture belongs to its own question, and a private one takes nothing
        // and what is not sent yet can not be added to: the agent would put it into another window's request
        if look && eyes != nil || seeing || unsent { later.append((t, look)); away = false; say("Next: “" + (t.count > 80 ? t.prefix(80) + "…" : t) + "”"); return }
        guard let base = Settings.interfaceURL else { return }
        let id = session, turn = voiceTurn
        away = false; said = t; voiced = speak; added += 1
        Task {
            let (path, status) = (try? await VoiceWire.add(t, session: id, base: base, key: Settings.key)) ?? ("queue", "")
            guard session == id, voiceTurn == turn else { return }          // stopped meanwhile: it was for that request
            if path == "status" { say(status); speakText(rules?.speech(status, first: false, final: true).chunks ?? []) }
            if path == "queue" || path.isEmpty { if working { later.append((t, false)) } else { send(t) } }
        }
    }
    /// The request is over without a reply, wherever it was stopped: nothing of it, and nothing that waited for it, goes on.
    private func dropped() {
        rules?.call("stopped"); unpoint()
        voiceTurn += 1; job = nil; later = []; unsent = false; added = 0; away = false
        working = false; step = ""; task = ""; turnID = ""
    }
    private func cancel() {
        guard working else { return }
        let t = task, id = turnID
        if seeing { job?.cancel() } else
        // without a name yet the stream is kept until the name comes (the interface works on when a client only hangs up)
        if t.isEmpty, id.isEmpty, let j = job { orphan?.job.cancel(); orphan = (voiceTurn, j) } else { job?.cancel() }
        let named = !(t.isEmpty && id.isEmpty)
        dropped()
        if seeing {
            hush(); say("Stopped."); eyes?.stop()
            return
        }
        hush(); say("Stopped.")
        // said only when it is so: "Stopped." over an agent that works on is what this was
        if named, let base = Settings.interfaceURL { Task { if !(await VoiceWire.cancel(task: t, turn: id, base: base, key: Settings.key)) { say("The agent could not be told to stop: it may work on.") } } }
    }

    // MARK: the voice

    private var speechTurn = 0
    private func hush(page: Bool = true) { if page, pageReads { onHush() }; if speaking { trace?.append("hush") }; speechTurn += 1; for l in lines { l.cancel() }; lines = []; line = nil; fetching = 0; pending = ""; speaker.stop(); refresh() }
    /// Sentences are fetched one at a time and played in order; a stop meanwhile drops what is still on its way.
    private var line: Task<Void, Never>?
    private var lines: [Task<Void, Never>] = []          // all of them since the last stop: the one fetching is the oldest
    private func speakText(_ chunks: [String], always: Bool = false) {
        guard !chunks.isEmpty, speak && !away || always, let base = Settings.interfaceURL else { return }
        if pageReads { if always { onHush() } else { voiced = false; return } }      // one at a time, and none from the middle on
        let mine = speechTurn, before = line
        fetching += chunks.count; refresh()
        line = Task {
            await before?.value
            for c in chunks {
                guard speechTurn == mine else { return }
                var wav = try? await VoiceWire.say(c, base: base, key: Settings.key)
                if wav == nil, speechTurn == mine {                    // once more; the reading does not go on with a step missing
                    try? await Task.sleep(for: .milliseconds(400))
                    if speechTurn == mine { wav = try? await VoiceWire.say(c, base: base, key: Settings.key) }
                }
                guard speechTurn == mine else { return }
                fetching = max(0, fetching - 1)
                if let wav, speaker.say(wav, text: c) { read = true; trace?.append("read: " + c) } else if wav == nil {
                    // what waits behind this one is not read either (a new number: no line in the queue is the current one)
                    speechTurn += 1; voiced = false; broke = true; pending = ""; fetching = 0
                    say("The voice did not work, so the rest is not read."); refresh(); return
                }
                refresh()
            }
        }
        if let line { lines.append(line) }
    }
}
