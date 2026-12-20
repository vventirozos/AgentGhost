import AppKit
import SwiftUI

@MainActor
final class Chat: ObservableObject {
    @Published var exchanges: [Exchange] = []
    @Published var draft = ""
    @Published var working = false
    @Published var sendRecent = Settings.sendRecent { didSet { Settings.sendRecent = sendRecent; if !sendRecent { watcher.forget() } } }
    @Published var wholeScreen = Settings.wholeScreen { didSet { Settings.wholeScreen = wholeScreen } }
    @Published var looking = ""                     // what the next question would show
    @Published var focusTick = 0
    @Published private(set) var preview: [(shot: Shot, caption: String)] = []     // what a question would send now
    @Published private(set) var previewNote = ""
    private var previewing: Task<Void, Never>?
    var enlarge: (Shot, String) -> Void = { _, _ in }
    var closeEnlarged: () -> Void = {}
    var close: () -> Void = {}
    var forgotten: () -> Void = {}                  // the view has to be made anew: SwiftUI keeps shown pictures alive
    var tallest: CGFloat = 620
    let watcher: Watcher
    private var session = UUID().uuidString
    private var job: Task<Void, Never>?
    private var last: Shot?                         // the newest picture the agent already has
    static let earlier = 3
    private var waiting = ""                        // text of the reply not shown yet
    private var showing: Task<Void, Never>?

    init(watcher: Watcher) {
        self.watcher = watcher
        watcher.onForget = { [weak self] in self?.dropPictures() }
    }

    /// Pausing, locking, hiding an app, new words: the pictures go from the conversation too, the words stay.
    private func dropPictures() {
        last = nil
        for i in exchanges.indices { exchanges[i].shots = [] }       // a question under way has its own copy in the request
        preview = []; previewNote = ""; closeEnlarged(); forgotten()
        if previewing != nil { opened() }
    }

    // MARK: the preview, only while the box is open

    /// A choice changed what would be sent: the old picture must not stand there as "goes with your question".
    func choiceChanged() { preview = []; previewNote = ""; refreshTarget(); if previewing != nil { opened() } }
    /// The picture being taken is thrown away.
    func opened() {
        previewing?.cancel()
        previewing = Task { while !Task.isCancelled { await look(); try? await Task.sleep(for: .seconds(Watcher.everySeconds)) } }
    }
    func closed() {
        previewing?.cancel(); previewing = nil
        preview = []; previewNote = ""; closeEnlarged()
    }
    private func look() async {
        guard !working, !watcher.locked else { return }
        if !preview.isEmpty, Watcher.nobodyThere { return }
        refreshTarget()
        let begun = watcher.epoch
        do {
            let now = try await watcher.now()
            guard !Task.isCancelled, watcher.epoch == begun, !working else { return }
            show(now)
        } catch {
            guard !Task.isCancelled, watcher.epoch == begun, !working else { return }
            preview = []; previewNote = error.localizedDescription
        }
    }
    func show(_ now: Shot) {
        let send = pictures(now)
        preview = (send.isEmpty ? [now] : send).map { ($0, $0.caption(now: now.at)) }
        previewNote = send.isEmpty ? "The agent already has this picture." : ""
    }
    /// What goes with a question asked now: the preview and the question use the same rule.
    private func pictures(_ now: Shot) -> [Shot] {
        let recent = Settings.sendRecent && !Settings.paused ? watcher.recent.pick(Chat.earlier, now: now.at, since: last?.at) : []
        return Chat.toSend(now, recent: recent, last: last)
    }

    func refreshTarget() {
        guard CGPreflightScreenCaptureAccess() else { looking = "No permission to see the screen yet"; return }
        guard let f = Watcher.front() else { looking = "No window in front"; return }
        looking = Hidden.window(f, among: Watcher.windows()) ? "\(f.app) is hidden: no picture will be sent" : wholeScreen ? "Sees: the whole screen" : "Sees: \(f.app)"
    }

    func clear() {
        stop(); exchanges = []; last = nil; session = UUID().uuidString; watcher.forget()
    }
    func stop() { job?.cancel(); job = nil }

    func ask() {
        let q = draft.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !q.isEmpty, !working else { return }
        draft = ""
        working = true
        preview = []; previewNote = ""
        let sent = Wire.withPictures(exchanges)                 // pictures too old to be sent again are not kept
        for i in exchanges.indices where !sent.contains(exchanges[i].id) { exchanges[i].shots = [] }
        let e = Exchange(question: q, shots: [], status: "Looking…")
        exchanges.append(e)
        job = Task { await run(e.id); working = false; focusTick += 1; if previewing != nil { opened() } }
    }

    /// What the agent does not have yet: the changes since the last question, and the picture of now unless it is the
    /// very same as last time (one changed digit is a new picture).
    nonisolated static func toSend(_ now: Shot, recent: [Shot], last: Shot?) -> [Shot] {
        let newer = recent.filter { s in last.map { s.at > $0.at } ?? true }
        return last?.jpeg == now.jpeg && newer.isEmpty ? [] : newer + [now]
    }

    private func edit(_ id: UUID, _ change: (inout Exchange) -> Void) {
        guard let i = exchanges.firstIndex(where: { $0.id == id }) else { return }
        change(&exchanges[i])
    }

    /// The reply is laid out again as a whole for each change: about ten times a second, less often when it is long.
    private func later(_ id: UUID, _ text: String) {
        waiting += text
        guard showing == nil else { return }
        let pause = 0.1 + Double(exchanges.first { $0.id == id }?.answer.utf8.count ?? 0) / 200_000
        showing = Task { try? await Task.sleep(for: .seconds(pause)); if !Task.isCancelled { showText(id) } }
    }
    private func showText(_ id: UUID) {
        showing?.cancel(); showing = nil
        guard !waiting.isEmpty else { return }
        let t = waiting; waiting = ""
        edit(id) { $0.answer += t; $0.status = "" }
    }

    private func run(_ id: UUID) async {
        guard let url = Settings.endpoint(Settings.address), !Settings.key.isEmpty else {
            edit(id) { $0.error = "Set the agent's address and key first (menu bar → Settings)."; $0.done = true; $0.status = "" }
            return
        }
        let begun = watcher.epoch
        do {
            let now = try await watcher.now()
            let shots = pictures(now), t = now.at
            edit(id) { $0.shots = shots.map { ($0, $0.caption(now: t)) } }
            last = now
        } catch {
            edit(id) { $0.error = Task.isCancelled ? "Stopped." : error.localizedDescription; $0.status = "" }
            if case ScreenError.hidden = error {} else { edit(id) { $0.done = true }; return }
        }
        if Task.isCancelled || watcher.epoch != begun {          // Stop, New, or something was hidden meanwhile
            edit(id) { $0.shots = []; $0.done = true; $0.status = ""; if $0.error.isEmpty { $0.error = "Stopped." } }
            last = nil
            return
        }
        edit(id) { $0.status = "Reading the screen…" }
        do {
            let r = try Wire.request(url: url, key: Settings.key, session: session, chat: exchanges)
            await Wire.ask(r) { [weak self] ev in
                if case .text(let t) = ev { self?.later(id, t); return }
                self?.showText(id)
                self?.edit(id) { e in
                    switch ev {
                    case .text: break
                    case .retract: e.answer = ""
                    case .step(let s): e.status = s
                    case .failed(let m): e.error = m; e.status = ""; e.done = true
                    case .finished: e.status = ""; e.done = true
                    }
                }
            }
        } catch { edit(id) { $0.error = error.localizedDescription } }
        showText(id)
        edit(id) {
            $0.done = true; $0.status = ""; if watcher.epoch != begun { $0.shots = [] }
            if $0.answer.isEmpty && $0.error.isEmpty { $0.error = Task.isCancelled ? "Stopped." : "The agent sent no answer." }
        }
        if watcher.epoch != begun { last = nil }
        if exchanges.first(where: { $0.id == id })?.answer.isEmpty ?? true { last = nil }   // it never got the picture
    }
}

// MARK: views

struct Reply: View {
    let text: String
    var body: some View {
        VStack(alignment: .leading, spacing: 8) {
            ForEach(Array(Reply.blocks(text).enumerated()), id: \.offset) { _, b in
                if b.code {
                    ScrollView(.horizontal, showsIndicators: false) {
                        Text(b.text).font(.system(size: 12, design: .monospaced)).textSelection(.enabled).padding(10)
                    }
                    .background(RoundedRectangle(cornerRadius: 10, style: .continuous).fill(Color.primary.opacity(0.07)))
                    .overlay(alignment: .topTrailing) {
                        Button { NSPasteboard.general.clearContents(); NSPasteboard.general.setString(b.text, forType: .string) }
                        label: { Image(systemName: "doc.on.doc").font(.system(size: 11)) }
                            .buttonStyle(.plain).padding(8).help("Copy").accessibilityLabel("Copy code")
                    }
                } else {
                    Text(Reply.inline(b.text)).textSelection(.enabled).fixedSize(horizontal: false, vertical: true)
                }
            }
        }
    }

    struct Block { var text: String; var code: Bool }
    static func blocks(_ s: String) -> [Block] {
        var out: [Block] = [], cur: [String] = [], code = false
        func close() {
            let t = cur.joined(separator: "\n").trimmingCharacters(in: .newlines)
            if !t.isEmpty { out.append(Block(text: t, code: code)) }
            cur = []
        }
        for l in s.components(separatedBy: "\n") {
            if l.trimmingCharacters(in: .whitespaces).hasPrefix("```") { close(); code.toggle() } else { cur.append(l) }
        }
        close()
        return out
    }
    static func inline(_ s: String) -> AttributedString {
        let lines = s.components(separatedBy: "\n").map { l -> String in
            let t = l.trimmingCharacters(in: .whitespaces)
            if t.hasPrefix("#"), let r = t.range(of: "^#{1,6} +", options: .regularExpression) { return "**" + t[r.upperBound...] + "**" }
            if t.hasPrefix("- ") || t.hasPrefix("* ") { return String(l.prefix { $0 == " " }) + "• " + t.dropFirst(2) }
            return l
        }.joined(separator: "\n")
        return (try? AttributedString(markdown: lines, options: .init(interpretedSyntax: .inlineOnlyPreservingWhitespace))) ?? AttributedString(s)
    }
}

/// The pictures of a question, the newest larger. A click shows one at the size it is sent.
struct Pictures: View {
    let shots: [(shot: Shot, caption: String)]
    let enlarge: (Shot, String) -> Void
    var body: some View {
        HStack(alignment: .bottom, spacing: 8) {
            ForEach(Array(shots.enumerated()), id: \.offset) { i, s in
                if let img = s.shot.image {
                    Button { enlarge(s.shot, s.caption) } label: {
                        VStack(alignment: .leading, spacing: 3) {
                            Image(nsImage: img).resizable().aspectRatio(contentMode: .fit)
                                .clipShape(RoundedRectangle(cornerRadius: 8, style: .continuous))
                                .overlay(RoundedRectangle(cornerRadius: 8, style: .continuous).stroke(Color.primary.opacity(0.15)))
                                .frame(height: i == shots.count - 1 ? 72 : 50, alignment: .bottom)      // a very wide one is lower
                            Text(s.caption.components(separatedBy: " · ").first ?? "").font(.system(size: 10)).foregroundStyle(.secondary)
                        }.contentShape(Rectangle())
                    }.buttonStyle(.plain).help(s.caption + "\nClick to enlarge").accessibilityLabel("Enlarge picture: " + s.caption)
                }
            }
        }
    }
}

struct ExchangeView: View {
    let e: Exchange
    let enlarge: (Shot, String) -> Void
    var body: some View {
        VStack(alignment: .leading, spacing: 10) {
            Text(e.question).font(.system(size: 13)).foregroundStyle(.white).textSelection(.enabled).fixedSize(horizontal: false, vertical: true)
                .padding(.horizontal, 13).padding(.vertical, 8)
                .background(RoundedRectangle(cornerRadius: 16, style: .continuous).fill(Look.accent))
                .frame(maxWidth: .infinity, alignment: .trailing).padding(.leading, 60)
            if !e.shots.isEmpty { Pictures(shots: e.shots, enlarge: enlarge).frame(maxWidth: .infinity, alignment: .trailing) }
            if !e.error.isEmpty { Label(e.error, systemImage: "exclamationmark.triangle").font(.system(size: 12)).foregroundStyle(.orange).fixedSize(horizontal: false, vertical: true) }
            if !e.answer.isEmpty { Reply(text: e.answer).font(.system(size: 13)) }
            if !e.status.isEmpty {
                HStack(spacing: 7) { ProgressView().controlSize(.small); Text(e.status).font(.system(size: 12)).foregroundStyle(.secondary) }
            }
        }.frame(maxWidth: .infinity, alignment: .leading)
    }
}

struct PanelView: View {
    @ObservedObject var chat: Chat
    @FocusState private var typing: Bool
    private var empty: Bool { chat.draft.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty }

    var body: some View {
        VStack(spacing: 12) {
            header
            if !chat.exchanges.isEmpty { conversation }
            if !chat.working { preview }
            question
            HStack(spacing: 8) {
                Toggle("Whole screen", isOn: $chat.wholeScreen).toggleStyle(Chip(symbol: "display")).help("Send the whole screen instead of the window in front")
                Toggle("Last 5 minutes", isOn: $chat.sendRecent).toggleStyle(Chip(symbol: "clock.arrow.circlepath")).help("Keep recent screen changes in memory and send up to three with a question")
                Spacer()
                Text("esc to close").font(.system(size: 11)).foregroundStyle(.tertiary)
            }
        }
        .padding(16)
        .frame(width: 600).frame(height: chat.exchanges.isEmpty ? nil : chat.tallest)
        .panelSurface()
        .onAppear { typing = true }
        .onChange(of: chat.focusTick) { typing = true }
        .onChange(of: chat.wholeScreen) { chat.choiceChanged() }
        .onChange(of: chat.sendRecent) { chat.choiceChanged() }
    }

    private var header: some View {
        HStack(spacing: 10) {
            Badge()
            VStack(alignment: .leading, spacing: 1) {
                Text("Ghost Screen").font(.system(size: 13, weight: .semibold))
                Text(chat.looking).font(.system(size: 11)).foregroundStyle(.secondary).lineLimit(1).truncationMode(.middle)
            }
            Spacer()
            if !chat.exchanges.isEmpty {
                Button { chat.clear() } label: { Image(systemName: "square.and.pencil") }.buttonStyle(RoundButton())
                    .help("New: forget this conversation and its pictures").accessibilityLabel("New conversation")
            }
            Button { chat.close() } label: { Image(systemName: "xmark") }.buttonStyle(RoundButton()).help("Close (Esc)").accessibilityLabel("Close")
        }
    }

    private var conversation: some View {
        ScrollViewReader { p in
            ScrollView {
                VStack(alignment: .leading, spacing: 22) { ForEach(chat.exchanges) { ExchangeView(e: $0, enlarge: chat.enlarge).id($0.id) } }
                Color.clear.frame(height: 1).id("end")
            }
            .scrollIndicators(.never)
            .onAppear { p.scrollTo("end", anchor: .bottom) }
            .onChange(of: chat.exchanges.last?.answer) { p.scrollTo("end", anchor: .bottom) }
            .onChange(of: chat.exchanges.count) { p.scrollTo("end", anchor: .bottom) }
        }
    }

    private var preview: some View {
        HStack(spacing: 14) {
            Pictures(shots: chat.preview, enlarge: chat.enlarge)
            Text(!chat.previewNote.isEmpty ? chat.previewNote : chat.preview.isEmpty ? "Taking a picture…" : "Goes with your question.\nClick to enlarge.")
                .font(.system(size: 11)).foregroundStyle(.secondary).lineLimit(4)
            Spacer(minLength: 0)
        }
        .frame(height: 90).padding(10)
        .background(RoundedRectangle(cornerRadius: 14, style: .continuous).fill(Color.primary.opacity(0.05)))
    }

    private var question: some View {
        HStack(alignment: .bottom, spacing: 8) {
            TextField(chat.exchanges.isEmpty ? "Ask about your screen" : "Ask something else", text: $chat.draft, axis: .vertical)
                .textFieldStyle(.plain).font(.system(size: 15)).lineLimit(1...5).focused($typing).padding(.vertical, 5)
                .onKeyPress(keys: [.return], phases: .down) { k in
                    guard k.modifiers.contains(.shift) else { return .ignored }
                    NSApp.sendAction(#selector(NSResponder.insertNewlineIgnoringFieldEditor(_:)), to: nil, from: nil)
                    return .handled
                }
                .onSubmit { chat.ask() }
            if chat.working {
                Button { chat.stop() } label: { Image(systemName: "stop.fill") }.buttonStyle(RoundButton(filled: true)).help("Stop").accessibilityLabel("Stop")
            } else {
                Button { chat.ask() } label: { Image(systemName: "arrow.up") }.buttonStyle(RoundButton(filled: !empty)).disabled(empty).help("Ask (Return)").accessibilityLabel("Ask")
            }
        }
        .padding(.leading, 14).padding([.trailing, .vertical], 7)
        .background(RoundedRectangle(cornerRadius: 21, style: .continuous).fill(Color.primary.opacity(0.07)))
        .overlay(RoundedRectangle(cornerRadius: 21, style: .continuous).strokeBorder(Color.primary.opacity(0.12)))
    }
}

/// One picture at the size it is sent, or as large as the window allows.
struct Enlarged: View {
    let image: NSImage
    var body: some View { Image(nsImage: image).resizable().aspectRatio(contentMode: .fit).frame(maxWidth: .infinity, maxHeight: .infinity).background(Color.black) }
}

/// (An object, not `@State`: that one is a macro now, and its plugin comes only with the full Xcode.)
@MainActor
final class SettingsForm: ObservableObject {
    @Published var address = Settings.address
    @Published var key = Settings.key
    @Published var words = Settings.hiddenWords.joined(separator: ", ")
    @Published var apps = Settings.userHidden
    var shownAgain: Set<String> = []
    @Published var problem = ""
}

struct SettingsView: View {
    @ObservedObject var f: SettingsForm
    let saved: () -> Void
    let close: () -> Void
    var body: some View {
        Form {
            TextField("Agent address", text: $f.address, prompt: Text("http://host:8000"))
            SecureField("Agent key", text: $f.key)
            TextField("Never capture windows titled", text: $f.words, axis: .vertical).lineLimit(2...4)
            if f.apps.isEmpty { Text("Password managers are never captured. Add an app from the menu bar while it is in front.").font(.caption).foregroundStyle(.secondary) }
            ForEach(f.apps, id: \.self) { a in
                HStack { Text(a).font(.caption); Spacer(); Button("Capture again") { f.apps.removeAll { $0 == a }; f.shownAgain.insert(a) }.controlSize(.small) }
            }
            if !f.problem.isEmpty { Text(f.problem).font(.caption).foregroundStyle(.orange) }
            HStack { Spacer(); Button("Cancel", action: close); Button("Save") {
                guard Settings.setKey(f.key) else { f.problem = "The key could not be saved in the Keychain."; return }
                Settings.address = f.address
                Settings.hiddenWords = Settings.words(f.words); Settings.show(f.shownAgain)
                saved()
                close()
            }.keyboardShortcut(.defaultAction).disabled(Settings.endpoint(f.address) == nil || f.key.isEmpty) }
        }.padding(20).frame(width: 460)
    }
}
