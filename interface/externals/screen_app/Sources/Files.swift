import AppKit
import SwiftUI
import UniformTypeIdentifiers

/// Questions about files. They go the dashboard's way: the file is stored in the agent's workspace, and the
/// conversation is an ordinary one that the agent remembers and the dashboard lists. Nothing leaves before a question.
@MainActor
final class FileChat: ObservableObject {
    struct Item: Identifiable, Equatable {
        let id = UUID()
        let url: URL
        let name: String
        let size: Int
        let temporary: Bool                         // a copy another app wrote for us: ours to delete
        var stored = ""                             // its name in the workspace, once it is there
        var error = ""
    }
    @Published private(set) var files: [Item] = []
    @Published private(set) var exchanges: [Exchange] = []
    @Published var draft = ""
    @Published private(set) var working = false
    @Published var notice = ""
    @Published var focusTick = 0
    @Published var over = false                     // a file is held over the window
    var voice: Voice?
    var close: () -> Void = {}
    var settings: () -> Void = {}
    var answered: () -> Void = {}
    var tallest: CGFloat = 620
    var following = true
    private(set) var session = UUID().uuidString
    var enlarge: (Large) -> Void = { _ in }
    private var sent: [UUID: String] = [:]          // what the agent was asked, by question: with the files' names
    private var job: Task<Void, Never>?
    private var task = "", turnID = ""

    nonisolated static let largest = 100 * 1024 * 1024          // what the agent takes in one file
    nonisolated static let quicks = [("Summarise", "Summarise this file for me: what it is, and what matters in it."),
                         ("What needs my attention?", "Read this file and tell me what needs my attention: deadlines, amounts, problems, things to decide. Say so if there is nothing."),
                         ("Keep this", "Add this file to your knowledge base, so that you can answer from it later. Then tell me in one sentence what it is.")]

    func add(_ urls: [URL], temporary: Bool = false) {
        notice = ""
        var bad: [String] = []
        for u in urls {
            let v = try? u.resourceValues(forKeys: [.isDirectoryKey, .isRegularFileKey, .fileSizeKey])
            let name = u.lastPathComponent.precomposedStringWithCanonicalMapping, size = v?.fileSize ?? 0
            let why = v?.isDirectory == true ? "\(name) is a folder: compress it first." : v?.isRegularFile != true ? "\(name) can't be read."
                : size == 0 ? "\(name) is empty." : size > FileChat.largest ? "\(name) is larger than 100 MB." : ""
            if !why.isEmpty { bad.append(why); if temporary { FileChat.discard(u) }; continue }
            if files.contains(where: { $0.url == u }) { continue }
            files.append(Item(url: u, name: name, size: size, temporary: temporary))
        }
        if !bad.isEmpty { notice = bad.prefix(3).joined(separator: " ") + (bad.count > 3 ? " And \(bad.count - 3) more." : "") }
    }
    /// The system's window for files, above ours (the reply window lies over ordinary ones). None chosen: an empty list.
    static func choose(_ done: @escaping @MainActor ([URL]) -> Void) {
        let p = NSOpenPanel()
        p.canChooseDirectories = false; p.allowsMultipleSelection = true; p.level = NSWindow.Level(NSWindow.Level.statusBar.rawValue + 1)
        NSApp.activate(ignoringOtherApps: true)
        p.begin { r in MainActor.assumeIsolated { done(r == .OK ? p.urls : []) } }
    }
    func remove(_ id: UUID) { guard !working else { return }; files.filter { $0.id == id }.forEach(FileChat.done); files.removeAll { $0.id == id } }
    private static func done(_ f: Item) { if f.temporary { discard(f.url) } }
    /// (each copy has a folder of its own, made by `DropView`)
    static func discard(_ u: URL) {
        let d = u.deletingLastPathComponent()
        if d.lastPathComponent.hasPrefix(DropView.folder) { try? FileManager.default.removeItem(at: d) }
    }

    func clear() {
        stop(); files.forEach(FileChat.done)
        files = []; exchanges = []; sent = [:]; session = UUID().uuidString; notice = ""; draft = ""; focusTick += 1
    }
    func stop() {
        guard working else { return }
        job?.cancel(); job = nil
        guard !task.isEmpty || !turnID.isEmpty, let base = Settings.interfaceURL else { return }        // still uploading: nothing was asked
        let t = task, i = turnID
        Task { if !(await VoiceWire.cancel(task: t, turn: i, base: base, key: Settings.key)) { notice = Chat.notStopped } }
    }
    func retry() {
        guard !working, let e = exchanges.last, e.answer.isEmpty || !e.error.isEmpty else { return }
        let again = sent[e.id]
        exchanges.removeLast(); sent[e.id] = nil
        ask(e.question, instruction: e.instruction, again: again)
    }
    /// The words with the names of the files that went up for them: the dashboard's own sentence (`composeUploadRequest`).
    nonisolated static func compose(_ question: String, _ stored: [String]) -> String {
        stored.isEmpty ? question : "\(question)\n\n(File just uploaded to the sandbox: \(stored.joined(separator: ", ")))"
    }

    func ask(_ text: String? = nil, instruction: String = "", again: String? = nil) {
        let q = (text ?? draft).trimmingCharacters(in: .whitespacesAndNewlines)
        guard !q.isEmpty, !working else { return }
        guard let base = Settings.interfaceURL, !Settings.key.isEmpty else { settings(); return }
        if text == nil { draft = "" }
        notice = ""; working = true; following = true; task = ""; turnID = ""
        let e = Exchange(question: q, shots: [], status: files.isEmpty ? "Thinking…" : "Sending the file…", instruction: instruction)
        exchanges.append(e)
        let id = e.id, key = Settings.key, mine = session
        job = Task {
            await run(id, words: instruction.isEmpty ? q : instruction, again: again, base: base, key: key, session: mine)
            guard session == mine else { working = false; return }
            working = false; focusTick += 1
        }
    }
    private func edit(_ id: UUID, _ change: (inout Exchange) -> Void) {
        if let i = exchanges.firstIndex(where: { $0.id == id }) { change(&exchanges[i]) }
    }
    /// What is not in the workspace yet goes up. Gives what went wrong, or "".
    func upload(session: String, base: URL, key: String, each: (String) -> Void) async -> String {
        for f in files where f.stored.isEmpty {
            each(f.name)
            do {
                let name = try await VoiceWire.upload(f.url, name: f.name, session: session, base: base, key: key)
                if let i = files.firstIndex(where: { $0.id == f.id }) { files[i].stored = name; files[i].error = "" }
            } catch {
                let stopped = Task.isCancelled || (error as? URLError)?.code == .cancelled
                if let i = files.firstIndex(where: { $0.id == f.id }) { files[i].error = stopped ? "Not sent" : error.localizedDescription }
                return stopped ? "Stopped. Nothing was asked." : "\(f.name) could not be sent: \(error.localizedDescription)"
            }
        }
        return ""
    }
    /// The names of the files that are there now. They go with this question and leave the list.
    func taken() -> [String] {
        let up = files.filter { !$0.stored.isEmpty }
        up.forEach(FileChat.done); files.removeAll { !$0.stored.isEmpty }
        return up.map(\.stored)
    }
    private func run(_ id: UUID, words: String, again: String?, base: URL, key: String, session mine: String) async {
        let wrong = await upload(session: mine, base: base, key: key) { n in self.edit(id) { $0.status = "Sending \(n)…" } }
        if !wrong.isEmpty { edit(id) { $0.error = wrong; $0.status = ""; $0.done = true }; return }
        if Task.isCancelled || session != mine { edit(id) { $0.error = "Stopped. Nothing was asked."; $0.status = ""; $0.done = true }; return }
        // (a question asked again after its files went up names them again; new files are added to it)
        // (one dropped while these went up is not there yet: it waits for the next question)
        sent[id] = FileChat.compose(again ?? words, taken())
        edit(id) { $0.status = "Thinking…" }
        let r = messages()
        var waiting = "", shown = Date.distantPast
        func flush() { if !waiting.isEmpty { let t = waiting; waiting = ""; edit(id) { $0.answer += t; $0.status = "" } }; shown = Date() }
        await VoiceWire.chat(r, session: mine, base: base, key: key) { [weak self] ev in
            guard let self, self.session == mine else { return }
            switch ev {
            case .task(let t): self.task = t
            case .id(let i): self.turnID = i
            case .text(let t):
                waiting += t                                     // laid out about ten times a second, less often when it is long
                if Date().timeIntervalSince(shown) > 0.1 + Double(self.exchanges.last?.answer.utf8.count ?? 0) / 60_000 { flush() }
            case .retract: waiting = ""; self.edit(id) { $0.answer = "" }
            case .step(let s): flush(); self.edit(id) { $0.status = s }
            case .failed(let m): self.edit(id) { $0.error = m }
            case .taken: self.edit(id) { $0.error = "Ghost still works on the last question here. Ask again in a moment." }
            case .stopped: self.edit(id) { $0.error = "Stopped." }
            case .finished, .unparsed: break
            }
        }
        guard session == mine else { return }
        flush()
        edit(id) {
            $0.status = ""; $0.done = true
            if $0.answer.isEmpty && $0.error.isEmpty { $0.error = Task.isCancelled ? "Stopped." : "The agent sent no answer." }
        }
        task = ""; turnID = ""
        if let e = exchanges.first(where: { $0.id == id }), !e.answer.isEmpty { AccessibilityNotification.Announcement("Answer ready").post(); answered() }
    }
    /// The conversation as the agent gets it. A question that failed is left out.
    func messages() -> [[String: String]] {
        exchanges.flatMap { e -> [[String: String]] in
            if e.done && e.answer.isEmpty { return [] }
            return [["role": "user", "content": sent[e.id] ?? e.question]] + (e.done ? [["role": "assistant", "content": e.answer]] : [])
        }
    }
    /// For the self-test and its pictures.
    func pose(_ e: [Exchange]) { exchanges = e }
    func clearFilesForPicture() { files = [] }
}

extension VoiceWire {
    /// A file as the web interface takes it. The quote and the line ends in a name are written as browsers write them.
    static func form(_ data: Data, name: String, mark: String) -> Data {
        let n = name.replacingOccurrences(of: "\"", with: "%22").replacingOccurrences(of: "\r", with: "%0D").replacingOccurrences(of: "\n", with: "%0A")
        var b = Data("--\(mark)\r\nContent-Disposition: form-data; name=\"file\"; filename=\"\(n)\"\r\nContent-Type: application/octet-stream\r\n\r\n".utf8)
        b.append(data); b.append(Data("\r\n--\(mark)--\r\n".utf8))
        return b
    }
    /// The file's name in the workspace: another one when that name was taken there.
    static func upload(_ file: URL, name: String, session: String, base: URL, key: String) async throws -> String {
        let body = try await Task.detached { form(try Data(contentsOf: file, options: .mappedIfSafe), name: name, mark: "ghost-file-boundary-7d1f") }.value
        var r = request(base, "api/upload", key: key, timeout: 300)
        r.url = r.url?.appending(queryItems: [URLQueryItem(name: "on_conflict", value: "rename"), URLQueryItem(name: "session_id", value: session)])
        r.httpMethod = "POST"; r.setValue("multipart/form-data; boundary=ghost-file-boundary-7d1f", forHTTPHeaderField: "Content-Type")
        r.httpBody = body
        let answer = try await checked(r)                    // (inside the `try?` below its error would be lost)
        let o = (try? JSONSerialization.jsonObject(with: answer)) as? [String: Any]
        guard let stored = o?["filename"] as? String, !stored.isEmpty else { throw VoiceError(o?["error"] as? String ?? "The agent did not say where it put the file.") }
        return stored
    }
}

/// Lies over the ghost in the menu bar and takes what is dropped on it. Clicks go through to the button.
final class DropView: NSView {
    static let folder = "ghost-ai-drop-"
    var over: (Bool) -> Void = { _ in }
    var fed: ([URL], Bool) -> Void = { _, _ in }
    var refused: (String) -> Void = { _ in }
    private let waiting = OperationQueue()

    override init(frame: NSRect) {
        super.init(frame: frame)
        registerForDraggedTypes([.fileURL] + NSFilePromiseReceiver.readableDraggedTypes.map { NSPasteboard.PasteboardType($0) })
        setAccessibilityElement(false)
    }
    required init?(coder: NSCoder) { nil }
    override func hitTest(_ p: NSPoint) -> NSView? { nil }

    override func draggingEntered(_ s: NSDraggingInfo) -> NSDragOperation { over(true); return .copy }
    override func draggingExited(_ s: NSDraggingInfo?) { over(false) }
    override func draggingEnded(_ s: NSDraggingInfo) { over(false) }
    override func performDragOperation(_ s: NSDraggingInfo) -> Bool { take(s.draggingPasteboard) }

    /// Files, or files another app will write for us (an attachment dragged out of Mail).
    func take(_ board: NSPasteboard) -> Bool {
        let urls = (board.readObjects(forClasses: [NSURL.self], options: [.urlReadingFileURLsOnly: true]) as? [URL]) ?? []
        if !urls.isEmpty { fed(urls, false); return true }
        let promises = (board.readObjects(forClasses: [NSFilePromiseReceiver.self]) as? [NSFilePromiseReceiver]) ?? []
        guard !promises.isEmpty else { return false }
        for p in promises {
            let d = FileManager.default.temporaryDirectory.appendingPathComponent(DropView.folder + UUID().uuidString)
            do { try FileManager.default.createDirectory(at: d, withIntermediateDirectories: true, attributes: [.posixPermissions: 0o700]) } catch { refused("No room for a copy: \(error.localizedDescription)"); return false }
            p.receivePromisedFiles(atDestination: d, options: [:], operationQueue: waiting) { [weak self] u, e in
                let why = e?.localizedDescription
                DispatchQueue.main.async { if let why { self?.refused("The other app did not hand over the file: \(why)") } else { self?.fed([u], true) } }
            }
        }
        return true
    }
}

struct FilesView: View {
    @ObservedObject var chat: FileChat
    @FocusState private var typing: Bool
    private var empty: Bool { chat.draft.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty }

    var body: some View {
        VStack(spacing: 12) {
            header
            if !chat.exchanges.isEmpty { conversation }
            if chat.files.isEmpty && chat.exchanges.isEmpty { plate } else if !chat.files.isEmpty { chips }
            if !chat.notice.isEmpty { Text(chat.notice).font(.system(size: 11)).foregroundStyle(.orange).frame(maxWidth: .infinity, alignment: .leading).fixedSize(horizontal: false, vertical: true) }
            question
            HStack(spacing: 8) {
                Text(chat.files.isEmpty ? "Drop a file here to add it" : "Sent when you ask").font(.system(size: 11)).foregroundStyle(.secondary)
                Spacer()
                Text("esc to close").font(.system(size: 11)).foregroundStyle(.secondary)
            }
        }
        .padding(16)
        .frame(width: 600).frame(height: chat.exchanges.isEmpty ? nil : chat.tallest)
        .environment(\.reply, ReplyWorld(session: chat.session, enlarge: { chat.enlarge($0) }, say: { chat.notice = $0 }))
        .panelSurface()
        .overlay { if chat.over { RoundedRectangle(cornerRadius: 24, style: .continuous).strokeBorder(Look.accent, lineWidth: 3) } }
        .dropDestination(for: URL.self) { urls, _ in let f = urls.filter(\.isFileURL); chat.add(f); return !f.isEmpty } isTargeted: { chat.over = $0 }
        .onAppear { typing = true }
        .onChange(of: chat.focusTick) { typing = true }
    }

    private var header: some View {
        HStack(spacing: 10) {
            Orb(size: 30)
            VStack(alignment: .leading, spacing: 1) {
                Text("Ask about a file").font(.system(size: 13, weight: .semibold))
                Text("Kept in Ghost's workspace and on the dashboard").font(.system(size: 11)).foregroundStyle(.secondary)
            }
            Spacer()
            HStack(spacing: 5) { Image(systemName: "tray.full.fill").font(.system(size: 9, weight: .semibold)); Text("Remembered").font(.system(size: 10, weight: .medium)) }
                .foregroundStyle(.orange).padding(.horizontal, 9).frame(height: 22).background(Capsule().fill(Color.orange.opacity(0.12)))
                .help("Ghost keeps these files and may remember what is said here, unlike questions about the screen.")
                .accessibilityLabel("Remembered: Ghost keeps the files and the conversation")
            if !chat.exchanges.isEmpty || !chat.files.isEmpty {
                Button { chat.clear() } label: { Image(systemName: "square.and.pencil") }.buttonStyle(RoundButton()).keyboardShortcut("n", modifiers: .command)
                    .help("New conversation (⌘N)").accessibilityLabel("New conversation")
            }
            Button { chat.close() } label: { Image(systemName: "xmark") }.buttonStyle(RoundButton()).help("Close (Esc)").accessibilityLabel("Close")
        }
    }
    /// Nothing here yet.
    private var plate: some View {
        VStack(spacing: 8) {
            Ghost().fill(Look.accent.opacity(0.8)).frame(width: 34, height: 34)
            Text("Drop a file here, or on the ghost in the menu bar").font(.system(size: 12)).foregroundStyle(.secondary)
            Button("Choose…") { choose() }.buttonStyle(QuickButton())
        }
        .frame(maxWidth: .infinity).padding(.vertical, 18)
        .background(RoundedRectangle(cornerRadius: 14, style: .continuous).strokeBorder(Color.primary.opacity(0.2), style: StrokeStyle(lineWidth: 1.5, dash: [6, 5])))
    }
    private func choose() { FileChat.choose { chat.add($0); chat.focusTick += 1 } }
    private var chips: some View {
        VStack(alignment: .leading, spacing: 10) {
            ScrollView {
                VStack(alignment: .leading, spacing: 6) {
                    ForEach(chat.files) { f in
                        HStack(spacing: 9) {
                            Image(nsImage: NSWorkspace.shared.icon(for: UTType(filenameExtension: f.url.pathExtension) ?? .data)).resizable().frame(width: 22, height: 22)
                            Text(f.name).font(.system(size: 12, weight: .medium)).lineLimit(1).truncationMode(.middle)
                            Text(f.error.isEmpty ? Int64(f.size).formatted(.byteCount(style: .file)) : f.error).font(.system(size: 11)).foregroundStyle(f.error.isEmpty ? Color.secondary : Color.orange).lineLimit(1)
                            Spacer(minLength: 4)
                            Button { chat.remove(f.id) } label: { Image(systemName: "xmark.circle.fill") }.buttonStyle(.plain).foregroundStyle(.secondary).disabled(chat.working).accessibilityLabel("Leave out \(f.name)")
                        }
                    }
                }
            }.frame(height: CGFloat(min(chat.files.count, 4)) * 28)
            HStack(spacing: 8) { ForEach(FileChat.quicks, id: \.0) { l, i in Button(l) { chat.ask(l, instruction: i) }.buttonStyle(QuickButton()) } }.disabled(chat.working)
        }
        .padding(12).frame(maxWidth: .infinity, alignment: .leading)
        .background(RoundedRectangle(cornerRadius: 14, style: .continuous).fill(Color.primary.opacity(0.05)))
    }
    private var conversation: some View {
        ScrollViewReader { p in
            ScrollView {
                VStack(alignment: .leading, spacing: 22) {
                    ForEach(chat.exchanges) { e in ExchangeView(e: e, voice: chat.voice, retry: e.id == chat.exchanges.last?.id && !chat.working ? { chat.retry() } : nil).id(e.id) }
                }
                Color.clear.frame(height: 1).id("end")
            }
            .onScrollGeometryChange(for: CGPoint.self) { g in
                CGPoint(x: g.contentOffset.y, y: g.contentSize.height - g.contentOffset.y - g.containerSize.height)
            } action: { old, new in
                if new.y < 40 { chat.following = true } else if new.x < old.x - 1 { chat.following = false }
            }
            .onAppear { p.scrollTo("end", anchor: .bottom) }
            .onChange(of: chat.exchanges.last?.answer) { if chat.following { p.scrollTo("end", anchor: .bottom) } }
            .onChange(of: chat.exchanges.last?.status) { if chat.following { p.scrollTo("end", anchor: .bottom) } }
            .onChange(of: chat.exchanges.count) { p.scrollTo("end", anchor: .bottom) }
        }
    }
    private var question: some View {
        HStack(alignment: .bottom, spacing: 8) {
            TextField(chat.exchanges.isEmpty ? "Ask about the file" : "Ask something else", text: $chat.draft, axis: .vertical)
                .textFieldStyle(.plain).font(.system(size: 15)).lineLimit(1...5).focused($typing).padding(.vertical, 5).accessibilityLabel("Question")
                .onKeyPress(keys: [.return], phases: .down) { k in
                    guard k.modifiers.contains(.shift) else { return .ignored }
                    NSApp.sendAction(#selector(NSResponder.insertNewlineIgnoringFieldEditor(_:)), to: nil, from: nil)
                    return .handled
                }
                .onSubmit { chat.ask() }
            if chat.working {
                Button { chat.stop() } label: { Image(systemName: "stop.fill") }.buttonStyle(RoundButton(filled: true)).keyboardShortcut(".", modifiers: .command).help("Stop (⌘.)").accessibilityLabel("Stop")
            } else {
                Button { chat.ask() } label: { Image(systemName: "arrow.up") }.buttonStyle(RoundButton(filled: !empty)).disabled(empty).help("Ask (Return)").accessibilityLabel("Ask")
            }
        }
        .padding(.leading, 14).padding([.trailing, .vertical], 7)
        .background(RoundedRectangle(cornerRadius: 21, style: .continuous).fill(Color.primary.opacity(0.07)))
        .overlay(RoundedRectangle(cornerRadius: 21, style: .continuous).strokeBorder(Color.primary.opacity(0.12)))
    }
}
