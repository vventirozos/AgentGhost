import AppKit
import SwiftUI

@MainActor
final class Chat: ObservableObject {
    @Published var exchanges: [Exchange] = []
    @Published var draft = ""
    @Published var working = false
    @Published var wholeScreen = Settings.wholeScreen { didSet { Settings.wholeScreen = wholeScreen } }
    @Published var looking = ""                     // what the next question would show
    @Published var focusTick = 0
    @Published private(set) var preview: [(shot: Shot, caption: String)] = []     // what a question would send now
    @Published private(set) var previewNote = ""
    @Published var textOnly = false                 // the next question goes without pictures
    @Published private(set) var allowed = CGPreflightScreenCaptureAccess()
    @Published var copied: UUID?
    @Published var target: Target = .front          // what the next question is about
    @Published private(set) var choices: [Win] = []
    @Published var pinned: Shot?                    // an area the owner marked: it goes instead of a new picture
    @Published var queued: String?                  // asked while an answer was coming: asked next
    @Published var notice = ""                      // something the owner should know until the next step
    @Published private(set) var quote: String?      // text selected in another app: the next question is about it
    @Published private(set) var quoteFrom = ""
    private var aboutText = false                   // the questions after it go without pictures too, until the box closes
    var voice: Voice?                               // for the question box's microphone and "Read aloud"
    var selectArea: () -> Void = {}
    var answered: () -> Void = {}
    var following = true                            // the conversation keeps to its end while the reader is there
    var settings: () -> Void = {}
    var permission: () -> Void = {}
    private var previewing: Task<Void, Never>?
    var enlarge: (Shot, String) -> Void = { _, _ in }
    var closeEnlarged: () -> Void = {}
    var pointAt: (Exchange, Bool) -> Void = { _, _ in }         // draw the ring; true: by itself, as the answer ends
    var unpoint: () -> Void = {}
    var close: () -> Void = {}
    var forgotten: () -> Void = {}                  // the view has to be made anew: SwiftUI keeps shown pictures alive
    var tallest: CGFloat = 620
    let watcher: Watcher
    var picture: (Target) async throws -> Shot      // takes it
    private var session = UUID().uuidString
    private var job: Task<Void, Never>?
    private var last: Shot?                         // the newest picture the agent already has
    private var waiting = ""                        // text of the reply not shown yet
    private var showing: Task<Void, Never>?

    init(watcher: Watcher) {
        self.watcher = watcher
        picture = { try await watcher.now(target: $0, read: true) }
        watcher.onForget.append { [weak self] in self?.dropPictures() }
    }

    /// Locking, hiding an app, new words: the pictures go from the conversation too, the words stay.
    private func dropPictures() {
        last = nil
        for i in exchanges.indices { exchanges[i].shots = []; exchanges[i].seen = nil }       // a question under way has its own copy in the request
        preview = []; previewNote = ""; pinned = nil; unqueue(); dropQuote()
        closeEnlarged(); unpoint(); forgotten()
        if previewing != nil { opened() }
    }

    // MARK: the preview, only while the box is open

    /// A choice changed what would be sent: the old picture must not stand there as "goes with your question".
    func choiceChanged() { preview = []; previewNote = ""; refreshTarget(); if previewing != nil { opened() } }
    /// A new picture every 3 seconds for as long as the box is open. The one being taken is thrown away.
    func opened() {
        previewing?.cancel()
        previewing = Task { while !Task.isCancelled { await look(); try? await Task.sleep(for: .seconds(3)) } }
    }
    func closed() {
        previewing?.cancel(); previewing = nil
        preview = []; previewNote = ""; closeEnlarged()
        target = .front; pinned = nil; unqueue(); dropQuote(); notice = ""
        forgotten()
    }
    /// The question that waited is not asked after all: it goes back to the field, behind what is typed there.
    private func unqueue() {
        guard let q = queued else { return }
        queued = nil
        draft = draft.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty ? q : draft + "\n" + q
    }
    static let longestQuote = 60_000                // characters: about 15,000 tokens
    /// Text selected in another app: the next question is about it, and no picture is taken.
    func take(_ text: String, from app: String) {
        let t = text.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !t.isEmpty else { return }
        quote = String(t.prefix(Chat.longestQuote)); quoteFrom = app
        notice = t.count > Chat.longestQuote ? "The text is very long: only its first \(Chat.longestQuote.formatted()) characters go." : ""
        unqueue()                                               // a question that waits was not about this text
        aboutText = true; textOnly = true; pinned = nil; preview = []; previewNote = ""
        focusTick += 1
    }
    /// Back to questions about the screen.
    func dropQuote() {
        if aboutText { textOnly = false }
        quote = nil; quoteFrom = ""; aboutText = false
    }
    func togglePictures() { aboutText = false; textOnly.toggle(); if !textOnly { choiceChanged() } }
    /// A one-click question about the selected text: `label` is what stands in the conversation.
    func quick(_ label: String, _ instruction: String) { if !working, quote != nil { ask(label, instruction: instruction) } }
    static func quicks(languages: [String] = Locale.preferredLanguages) -> [(String, String)] {
        var names: [String] = []
        for l in languages { if let c = Locale(identifier: l).language.languageCode?.identifier, let n = Locale(identifier: "en").localizedString(forLanguageCode: c), !names.contains(n) { names.append(n) } }
        let to = names.first ?? "English"
        let other = names.count > 1 ? "If it is in \(to) already, translate it into \(names[1])." : "If it is in \(to) already, say so and ask me which language I want."
        return [("Explain", "Explain the selected text in plain words. Be short."),
                ("Translate", "Translate the selected text into \(to). \(other) Give the translation alone."),
                ("Shorten", "Make the selected text shorter and keep its meaning, its language and its tone. Give the new text alone."),
                ("Draft a reply", "Write a reply to the selected text that I could send, in its language. Answer each thing it asks for. Where I have to decide or know something, do not decide for me: leave a gap in square brackets, like [yes / no]. Give the reply alone.")]
    }
    /// An area just marked: it replaces every other choice.
    func pin(_ s: Shot) { dropQuote(); notice = ""; pinned = s; target = .front }
    private func look() async {
        guard !working, !watcher.locked, !aboutText else { return }
        if !preview.isEmpty, Watcher.nobodyThere { return }
        refreshTarget()
        if let p = pinned { show(p); return }
        let begun = watcher.epoch, aim = target
        do {
            let now = try await watcher.now(target: aim)
            guard !Task.isCancelled, watcher.epoch == begun, !working else { return }
            show(now)
        } catch {
            guard !Task.isCancelled, watcher.epoch == begun, !working else { return }
            preview = []; previewNote = error.localizedDescription
            if case ScreenError.gone = error, target == aim { target = .front }
            if case ScreenError.nothing = error, case .display = aim, target == aim { target = .front }
        }
    }
    func show(_ now: Shot) {
        let send = Chat.toSend(now, last: last)
        preview = (send.isEmpty ? [now] : send).map { ($0, $0.caption(now: now.at)) }
        previewNote = send.isEmpty ? "The agent already has this picture." : ""
    }
    /// What goes with a question asked now, for the preview and the question alike: the picture of now, unless it is the very
    /// same as last time (one changed digit is a new picture). A marked area always goes.
    nonisolated static func toSend(_ now: Shot, last: Shot?) -> [Shot] { !now.area && last?.jpeg == now.jpeg ? [] : [now] }

    func refreshTarget() {
        let had = allowed
        allowed = CGPreflightScreenCaptureAccess()
        if had, !allowed { watcher.forget() }                   // taken back while running
        guard allowed else { looking = "No permission to see the screen yet"; return }
        let all = Watcher.windows()
        choices = Watcher.choices(all)
        if pinned != nil { looking = "Sees: the area you marked"; return }
        switch target {
        case .window(let id):
            let everywhere = Watcher.windows(everywhere: true)
            if let w = everywhere.first(where: { $0.id == id }), !Hidden.window(w, among: everywhere) { looking = "Sees: " + (w.title.isEmpty ? w.app : "\(w.app) — \(w.title)"); return }
            target = .front
        case .display(let id):
            let names = Watcher.displays()
            if let d = names.first(where: { $0.id == id }) { looking = names.count > 1 ? "Sees: all of \(d.name)" : "Sees: the whole screen"; return }
            target = .front
        case .front: break
        }
        guard let f = Watcher.front(all) else { looking = "No window in front"; return }
        looking = Hidden.window(f, among: Watcher.windows()) ? "\(f.app) is hidden: no picture will be sent"
            : wholeScreen ? "Sees: the whole screen, \(f.app) in front"
            : "Sees: \(f.app)"
    }
    var ready: Bool { Settings.endpoint(Settings.address) != nil && !Settings.key.isEmpty }

    /// A failed question, asked again as it is now: the failed one goes.
    func retry(_ id: UUID) {
        guard !working, let e = exchanges.last, e.id == id, e.answer.isEmpty || !e.error.isEmpty else { return }
        guard ready else { settings(); return }                 // (the failed question stays where it is)
        exchanges.removeLast(); last = nil                      // the agent has no picture of a question that failed
        if !allowed { textOnly = true }                         // it was asked without pictures, and there can be none
        if let t = e.quote { quote = t; aboutText = true; textOnly = true }
        ask(e.question, instruction: e.instruction)
    }
    func copy(_ e: Exchange) {
        NSPasteboard.general.clearContents(); NSPasteboard.general.setString(e.shown, forType: .string)
        copied = e.id
        Task { try? await Task.sleep(for: .seconds(1.5)); if copied == e.id { copied = nil } }
    }

    func clear() {
        restart(); watcher.forget()
    }
    func restart() { stop(); exchanges = []; last = nil; session = UUID().uuidString }

    /// What a question asked by voice tells the voice while it is answered.
    enum Heard: Equatable { case text(String), retract, step(String), refused(String, aloud: String), ended(String, error: String) }
    /// Stop closes the stream and tells the agent: a turn nobody reads would otherwise run on.
    func stop() {
        queued = nil; job?.cancel(); job = nil
        guard let t = turn else { return }
        turn = nil
        Task { if !(await tellStop(t.name, t.reported)) { notice = Chat.notStopped; worksOn() } }
    }
    var worksOn: () -> Void = {}
    static let notStopped = "The agent could not be told to stop: it may work on."
    /// The request under way as the agent knows it: our own name for it until the agent's first line names it.
    private(set) var turn: (exchange: UUID, name: String, reported: Bool)?
    var tellStop: (String, Bool) async -> Bool = { name, reported in
        guard let u = Settings.endpoint(Settings.address) else { return false }
        return await Wire.cancel(turn: name, reported: reported, chat: u, key: Settings.key)
    }
    func began(_ exchange: UUID, turn id: String) { turn = (exchange, Wire.expected(id), false) }
    func named(_ exchange: UUID, _ name: String) { if turn?.exchange == exchange { turn = (exchange, name, true) } }
    func ended(_ exchange: UUID) { if turn?.exchange == exchange { turn = nil } }

    /// `aloud`: asked by voice. It is told all of the answer so far (without the line for the ring), and last how it ended.
    func ask(_ text: String? = nil, instruction: String = "", short: Bool = true, aloud: ((Heard) -> Void)? = nil) {
        let q = (text ?? draft).trimmingCharacters(in: .whitespacesAndNewlines)
        guard !q.isEmpty else { return }
        guard ready else { settings(); return }                 // the question stays where it was typed
        if working { if queued == nil, text == nil { queued = q; draft = "" }; return }      // one waits; its picture is taken when it goes
        if text == nil { draft = "" }
        notice = ""; unpoint()
        let begun = watcher.epoch
        working = true
        following = true
        let words = textOnly, pin = pinned, aim = target
        textOnly = aboutText; pinned = nil
        preview = []; previewNote = ""
        let sent = Wire.withPictures(exchanges)                 // pictures too old to be sent again are not kept
        for i in exchanges.indices where !sent.contains(exchanges[i].id) { exchanges[i].shots = []; exchanges[i].seen = nil }
        var e = Exchange(question: q, shots: [], status: "Looking…", quote: quote, instruction: instruction)
        e.aloud = aloud != nil && short
        quote = nil; quoteFrom = ""
        exchanges.append(e)
        job = Task {
            await run(e.id, words: words, pin: pin, target: aim, begun: begun, aloud: aloud); working = false
            if let aloud { let x = exchanges.first { $0.id == e.id }; aloud(.ended(x?.shown ?? "", error: x?.error ?? "Stopped.")) }
            focusTick += 1
            if let q = queued { queued = nil; ask(q) } else if previewing != nil { opened() }
        }
    }

    /// The next of several places, or the one before.
    func turn(_ id: UUID, by n: Int) {
        guard let e = exchanges.first(where: { $0.id == id }), e.places.indices.contains(e.showing + n) else { return }
        edit(id) { $0.showing += n }
        if let e = exchanges.first(where: { $0.id == id }) { notice = ""; pointAt(e, false) }
    }
    private func edit(_ id: UUID, _ change: (inout Exchange) -> Void) {
        guard let i = exchanges.firstIndex(where: { $0.id == id }) else { return }
        change(&exchanges[i])
    }

    /// The reply is laid out again as a whole for each change: about ten times a second, less often when it is long.
    private func later(_ id: UUID, _ text: String) {
        waiting += text
        guard showing == nil else { return }
        // measured: laying out 10 KB takes 0.09 s, 100 KB 0.44 s; the pause stays about four times that
        let pause = 0.1 + Double(exchanges.first { $0.id == id }?.answer.utf8.count ?? 0) / 60_000
        showing = Task { try? await Task.sleep(for: .seconds(pause)); if !Task.isCancelled { showText(id) } }
    }
    private func showText(_ id: UUID) {
        showing?.cancel(); showing = nil
        guard !waiting.isEmpty else { return }
        let t = waiting; waiting = ""
        edit(id) { $0.answer += t; $0.status = "" }
    }

    private func run(_ id: UUID, words: Bool = false, pin: Shot? = nil, target aim: Target = .front, begun: Int, aloud: ((Heard) -> Void)? = nil) async {
        guard let url = Settings.endpoint(Settings.address), !Settings.key.isEmpty else {
            edit(id) { $0.error = "Set the agent's address and key first (menu bar → Settings)."; $0.done = true; $0.status = "" }
            return
        }
        if watcher.epoch != begun {                             // forgotten between the question and now
            edit(id) { $0.error = "Stopped: the pictures were just forgotten."; $0.done = true; $0.status = "" }
            return
        }
        if !words { do {
            let now: Shot
            if let pin { now = pin } else { now = try await picture(aim) }
            let shots = Chat.toSend(now, last: last), t = Date()
            edit(id) { $0.shots = shots.map { ($0, $0.caption(now: t)) }; $0.seen = now; $0.points = true; $0.large = now.shrunk }
            last = now
        } catch {
            edit(id) { $0.error = Task.isCancelled ? "Stopped." : error.localizedDescription; $0.status = "" }
            if case ScreenError.gone = error, target == aim { target = .front }
            if case ScreenError.nothing = error, case .display = aim, target == aim { target = .front }
            if let aloud {                                      // nobody looks at the box: without a picture nothing is asked
                if let s = error as? ScreenError { aloud(.refused(s.localizedDescription, aloud: s.spoken)) }
                edit(id) { $0.done = true }; return
            }
            if case ScreenError.hidden = error {} else { edit(id) { $0.done = true }; return }
        } }
        if Task.isCancelled || watcher.epoch != begun {          // Stop, New, or something was hidden meanwhile
            edit(id) { $0.shots = []; $0.seen = nil; $0.done = true; $0.status = ""; if $0.error.isEmpty { $0.error = "Stopped." } }
            last = nil
            return
        }
        edit(id) { $0.status = words ? "Thinking…" : "Reading the screen…" }
        do {
            let rid = Wire.newID()
            let r = try Wire.request(url: url, key: Settings.key, session: session, chat: exchanges, id: rid)
            began(id, turn: rid)
            var whole = ""
            await Wire.ask(r, named: { [weak self] n in self?.named(id, n) }) { [weak self] ev in
                switch ev {
                case .text(let t): whole += t; aloud?(.text(Point.soFar(whole)))
                case .retract: whole = ""; aloud?(.retract)
                case .step(let s): aloud?(.step(s))
                default: break
                }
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
        ended(id)
        showText(id)
        edit(id) {
            $0.done = true; $0.status = ""; if watcher.epoch != begun { $0.shots = []; $0.seen = nil }
            if $0.answer.isEmpty && $0.error.isEmpty { $0.error = Task.isCancelled ? "Stopped." : "The agent sent no answer." }
        }
        if watcher.epoch != begun { last = nil }
        if exchanges.first(where: { $0.id == id })?.answer.isEmpty ?? true { last = nil }   // it never got the picture
        if let e = exchanges.first(where: { $0.id == id }), e.done, !e.answer.isEmpty {
            AccessibilityNotification.Announcement("Answer ready").post()
            answered()
            if e.error.isEmpty, e.point != nil, e.seen != nil { pointAt(e, true) }
        }
    }
}

// MARK: views

struct Reply: View {
    let text: String
    @Environment(\.reply) private var world
    var body: some View {
        VStack(alignment: .leading, spacing: 8) {
            ForEach(Array(Reply.blocks(text).enumerated()), id: \.offset) { _, b in block(b) }
        }
        .environment(\.openURL, OpenURLAction { u in
            if let p = Media.own(u.absoluteString, base: Settings.interfaceURL) { world?.save(p); return .handled }
            return ["http", "https", "mailto"].contains(u.scheme?.lowercased() ?? "") ? .systemAction : .discarded
        })
    }

    @ViewBuilder private func block(_ b: Block) -> some View {
        switch b.kind {
        case .code(let lang):
            VStack(alignment: .leading, spacing: 0) {
                HStack {
                    Text(lang.isEmpty ? "code" : lang).font(.system(size: 10, weight: .medium)).foregroundStyle(.secondary)
                    Spacer()
                    CopyButton(text: b.text)
                }.padding(.horizontal, 10).padding(.vertical, 4).background(Color.primary.opacity(0.05))
                ScrollView(.horizontal) {
                    Text(b.text).font(.system(size: 12, design: .monospaced)).textSelection(.enabled).fixedSize().padding(10)
                }
            }
            .background(RoundedRectangle(cornerRadius: 10, style: .continuous).fill(Color.primary.opacity(0.07)))
            .clipShape(RoundedRectangle(cornerRadius: 10, style: .continuous))
        case .table(let rows):
            ScrollView(.horizontal) {
                Grid(alignment: .leading, horizontalSpacing: 14, verticalSpacing: 5) {
                    ForEach(Array(rows.enumerated()), id: \.offset) { i, row in
                        GridRow {
                            ForEach(Array(row.enumerated()), id: \.offset) { _, cell in
                                Text(Reply.inline(cell)).font(.system(size: 12, weight: i == 0 ? .semibold : .regular)).textSelection(.enabled)
                            }
                        }
                        if i == 0 { Divider() }
                    }
                }.padding(10).fixedSize()
            }
            .background(RoundedRectangle(cornerRadius: 10, style: .continuous).strokeBorder(Color.primary.opacity(0.12)))
        case .item(let mark, let depth):
            HStack(alignment: .firstTextBaseline, spacing: 6) {
                Text(mark).foregroundStyle(.secondary).frame(minWidth: 14, alignment: .trailing)
                Text(Reply.inline(b.text)).textSelection(.enabled).fixedSize(horizontal: false, vertical: true)
            }.padding(.leading, CGFloat(depth) * 16).padding(.top, -4)
        case .quote:
            Text(Reply.inline(b.text)).foregroundStyle(.secondary).textSelection(.enabled).fixedSize(horizontal: false, vertical: true)
                .padding(.leading, 10).overlay(alignment: .leading) { Rectangle().fill(Look.accent).frame(width: 3) }
        case .rule:
            Divider()
        case .picture(let path):
            RemotePicture(alt: b.text, it: Remote.get(path, session: world?.session ?? ""))
        case .text:
            Text(Reply.inline(b.text)).textSelection(.enabled).fixedSize(horizontal: false, vertical: true)
        }
    }

    enum Kind: Equatable { case text, code(String), table([[String]]), item(String, Int), quote, rule, picture(String) }
    struct Block: Equatable { var text: String; var kind: Kind
        var code: Bool { if case .code = kind { return true }; return false } }

    static func cells(_ l: String) -> [String] {
        var t = l.trimmingCharacters(in: .whitespaces)
        if t.hasPrefix("|") { t.removeFirst() }
        if t.hasSuffix("|") { t.removeLast() }
        return t.components(separatedBy: "|").map { $0.trimmingCharacters(in: .whitespaces) }
    }
    static func blocks(_ s: String) -> [Block] {
        var out: [Block] = [], text: [String] = [], code: [String]? = nil, lang = ""
        func flush() {
            let t = text.joined(separator: "\n").trimmingCharacters(in: .newlines)
            if !t.isEmpty { out.append(Block(text: t, kind: .text)) }
            text = []
        }
        let lines = s.components(separatedBy: "\n")
        var i = 0
        while i < lines.count {
            var l = lines[i], t = l.trimmingCharacters(in: .whitespaces)
            defer { i += 1 }
            if t.hasPrefix("```") {
                if let c = code { out.append(Block(text: c.joined(separator: "\n"), kind: .code(lang))); code = nil }
                else { flush(); code = []; lang = String(t.dropFirst(3)).trimmingCharacters(in: .whitespaces) }
                continue
            }
            if code != nil { code!.append(l); continue }
            // our pictures stand on their own, after the line they were in
            var rest = l, found: [(alt: String, path: String)] = []
            if !t.hasPrefix("|") { (rest, found) = Media.pictures(in: l, base: Settings.interfaceURL) }
            defer { if !found.isEmpty { flush(); for f in found { out.append(Block(text: f.alt, kind: .picture(f.path))) } } }
            if !found.isEmpty { l = rest; t = l.trimmingCharacters(in: .whitespaces); if ["", "-", "*", "+", ">"].contains(t) { continue } }
            // a table: a row of cells, then a line of dashes
            if t.hasPrefix("|"), i + 1 < lines.count,
               lines[i + 1].trimmingCharacters(in: .whitespaces).range(of: #"^\|?\s*:?-{2,}:?\s*(\|\s*:?-{2,}:?\s*)*\|?$"#, options: .regularExpression) != nil {
                flush()
                var rows = [cells(l)]; i += 2
                while i < lines.count, lines[i].trimmingCharacters(in: .whitespaces).hasPrefix("|") { rows.append(cells(lines[i])); i += 1 }
                i -= 1
                out.append(Block(text: rows.map { $0.joined(separator: "\t") }.joined(separator: "\n"), kind: .table(rows)))
                continue
            }
            if t.range(of: #"^(-{3,}|\*{3,}|_{3,})$"#, options: .regularExpression) != nil { flush(); out.append(Block(text: "", kind: .rule)); continue }
            let depth = (l.prefix { $0 == " " }.count) / 2
            if t.hasPrefix("- ") || t.hasPrefix("* ") || t.hasPrefix("+ ") {
                flush(); out.append(Block(text: String(t.dropFirst(2)), kind: .item("•", depth))); continue
            }
            if let r = t.range(of: #"^\d{1,3}[.)] "#, options: .regularExpression) {
                flush(); out.append(Block(text: String(t[r.upperBound...]), kind: .item(String(t[..<r.upperBound]).trimmingCharacters(in: .whitespaces), depth))); continue
            }
            if t.hasPrefix(">") {
                let q = String(t.drop { $0 == ">" }).trimmingCharacters(in: .whitespaces)
                if case .quote = out.last?.kind, text.isEmpty { out[out.count - 1].text += "\n" + q } else { flush(); out.append(Block(text: q, kind: .quote)) }
                continue
            }
            if t.isEmpty { flush(); continue }
            text.append(l)
        }
        if let c = code { out.append(Block(text: c.joined(separator: "\n"), kind: .code(lang))) }     // still being written
        flush()
        return out
    }
    static func inline(_ s: String) -> AttributedString {
        let lines = s.components(separatedBy: "\n").map { l -> String in
            let t = l.trimmingCharacters(in: .whitespaces)
            if t.hasPrefix("#"), let r = t.range(of: "^#{1,6} +", options: .regularExpression) { return "**" + t[r.upperBound...] + "**" }
            return l
        }.joined(separator: "\n")
        return (try? AttributedString(markdown: lines, options: .init(interpretedSyntax: .inlineOnlyPreservingWhitespace))) ?? AttributedString(s)
    }
}

/// "Copy", then "Copied" for a moment. (Its state is an object: `@State` needs a macro the Command Line Tools lack.)
final class Flash: ObservableObject { @Published var on = false }
struct CopyButton: View {
    let text: String
    var label = "Copy"
    @StateObject private var done = Flash()
    var body: some View {
        Button {
            NSPasteboard.general.clearContents(); NSPasteboard.general.setString(text, forType: .string)
            done.on = true
            let d = done; Task { try? await Task.sleep(for: .seconds(1.5)); d.on = false }
        } label: { Label(done.on ? "Copied" : label, systemImage: done.on ? "checkmark" : "doc.on.doc").font(.system(size: 11)) }
            .buttonStyle(.plain).foregroundStyle(.secondary)
    }
}

/// The pictures of a question, the newest larger. A click shows one at the size it is sent.
struct Pictures: View {
    let shots: [(shot: Shot, caption: String)]
    var height: CGFloat = 72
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
                                .frame(height: i == shots.count - 1 ? height : height * 0.7, alignment: .bottom)      // a very wide one is lower
                            if height > 40 { Text(s.caption.components(separatedBy: " · ").first ?? "").font(.system(size: 11)).foregroundStyle(.secondary) }
                        }.contentShape(Rectangle())
                    }.buttonStyle(.plain).help(s.caption + "\nClick to enlarge").accessibilityLabel("Picture: " + s.caption + ". Enlarge.")
                }
            }
        }
    }
}

struct ExchangeView: View {
    let e: Exchange
    var enlarge: (Shot, String) -> Void = { _, _ in }
    var voice: Voice?
    var show: (() -> Void)?             // the place it points at, again
    var turn: (Int) -> Void = { _ in }  // to another of its places
    var retry: (() -> Void)?            // only for the last one, when it failed
    var body: some View {
        VStack(alignment: .leading, spacing: 10) {
            Text(e.question).font(.system(size: 13)).foregroundStyle(.white).textSelection(.enabled).fixedSize(horizontal: false, vertical: true)
                .padding(.horizontal, 13).padding(.vertical, 8)
                .background(RoundedRectangle(cornerRadius: 16, style: .continuous).fill(Look.accent))
                .frame(maxWidth: .infinity, alignment: .trailing).padding(.leading, 60)
                .accessibilityLabel("You asked: " + e.question)
            if let q = e.quote {
                Text(q).font(.system(size: 11)).foregroundStyle(.secondary).lineLimit(3).multilineTextAlignment(.leading)
                    .padding(.leading, 10).overlay(alignment: .leading) { Rectangle().fill(Look.accent).frame(width: 3) }
                    .frame(maxWidth: 380, alignment: .leading).frame(maxWidth: .infinity, alignment: .trailing).accessibilityLabel("About the text: " + q.prefix(300))
            }
            if !e.shots.isEmpty { Pictures(shots: e.shots, enlarge: enlarge).frame(maxWidth: .infinity, alignment: .trailing) }
            if !e.error.isEmpty {
                HStack(alignment: .firstTextBaseline, spacing: 6) {
                    Image(systemName: "exclamationmark.triangle.fill").foregroundStyle(.orange)
                    Text(e.error).fixedSize(horizontal: false, vertical: true)
                }.font(.system(size: 12))
            }
            if !e.shown.isEmpty { Reply(text: e.shown).font(.system(size: 13)).accessibilityElement(children: .contain).accessibilityLabel("Answer") }
            if !e.status.isEmpty {
                HStack(spacing: 7) { ProgressView().controlSize(.small); Text(e.status).font(.system(size: 12)).foregroundStyle(.secondary) }
            }
            if e.done {
                HStack(spacing: 14) {
                    let all = e.seen == nil ? 0 : e.places.count
                    if all > 1 {
                        HStack(spacing: 4) {
                            Button { turn(-1) } label: { Image(systemName: "chevron.left").frame(width: 18, height: 18).contentShape(Rectangle()) }.disabled(e.showing == 0).opacity(e.showing == 0 ? 0.35 : 1).help("The place before").accessibilityLabel("The place before")
                            Button { show?() } label: { Text("\(e.showing + 1) of \(all)").monospacedDigit() }.help("Show this place again: " + (e.point?.label ?? ""))
                            Button { turn(1) } label: { HStack(spacing: 3) { Text("Next"); Image(systemName: "chevron.right") }.frame(height: 18).contentShape(Rectangle()) }.disabled(e.showing + 1 >= all).opacity(e.showing + 1 >= all ? 0.35 : 1).help("Show the next place")
                        }.font(.system(size: 11, weight: .semibold)).buttonStyle(.plain).foregroundStyle(Look.accent)
                    } else if let show, let p = e.point, e.seen != nil {
                        Button { show() } label: { Label("Show where", systemImage: "scope").font(.system(size: 11, weight: .semibold)) }
                            .buttonStyle(.plain).foregroundStyle(Look.accent).help(p.label.isEmpty ? "Show the place on the screen" : "Show it on the screen: " + p.label)
                    }
                    if !e.answer.isEmpty { CopyButton(text: e.shown, label: "Copy answer") }
                    if !e.answer.isEmpty, let v = voice {
                        Button { v.readAloud(e.shown) } label: { Label("Read aloud", systemImage: "speaker.wave.2").font(.system(size: 11)) }
                            .buttonStyle(.plain).foregroundStyle(.secondary).help("Read this answer aloud")
                    }
                    if let retry, e.answer.isEmpty || !e.error.isEmpty {
                        Button { retry() } label: { Label("Try again", systemImage: "arrow.clockwise").font(.system(size: 11)) }
                            .buttonStyle(.plain).foregroundStyle(Look.accent).help("Ask this again")
                    }
                }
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
            if let q = chat.quote { selected(q) } else { preview }
            question
            HStack(spacing: 8) {
                if chat.quote == nil {
                    Toggle("Whole screen", isOn: $chat.wholeScreen).toggleStyle(Chip(symbol: "display")).keyboardShortcut("1", modifiers: .command)
                        .help("Send the whole screen instead of the window in front (⌘1)")
                }
                Spacer()
                Text("esc to close").font(.system(size: 11)).foregroundStyle(.secondary)
            }
        }
        .padding(16)
        .frame(width: 600).frame(height: chat.exchanges.isEmpty ? nil : chat.tallest)
        .panelSurface()
        .onAppear { typing = true }
        .onChange(of: chat.focusTick) { typing = true }
        .onChange(of: chat.wholeScreen) { chat.choiceChanged() }
        .onChange(of: chat.target) { chat.choiceChanged() }
    }

    private var header: some View {
        HStack(spacing: 10) {
            Orb(size: 30)
            VStack(alignment: .leading, spacing: 1) {
                Text(chat.quote != nil ? "Ask about the selected text" : "Ask about your screen").font(.system(size: 13, weight: .semibold))
                Menu {
                    Button("The window in front") { chat.pinned = nil; chat.target = .front }
                    Section("Windows") {
                        ForEach(chat.choices.prefix(20), id: \.id) { w in
                            Button(String((w.title.isEmpty ? w.app : "\(w.app) — \(w.title)").prefix(70))) { chat.pinned = nil; chat.target = .window(w.id) }
                        }
                    }
                    Section("Displays") {
                        ForEach(Watcher.displays(), id: \.id) { d in Button(d.name) { chat.pinned = nil; chat.target = .display(d.id) } }
                    }
                    Divider()
                    Button("Mark an Area…") { chat.selectArea() }
                } label: {
                    Text(chat.quote == nil ? chat.looking : chat.quoteFrom.isEmpty ? "No picture goes with it" : "From \(chat.quoteFrom). No picture goes with it.").font(.system(size: 11)).lineLimit(1).truncationMode(.middle)
                }
                .menuStyle(.button).buttonStyle(.plain).menuIndicator(chat.quote == nil ? .visible : .hidden).foregroundStyle(.secondary).disabled(chat.quote != nil)
                .frame(maxWidth: 420, alignment: .leading)
                .help("What the next question is about: click to choose another window, a display or an area")
            }
            Spacer()
            HStack(spacing: 5) { Image(systemName: "lock.fill").font(.system(size: 9, weight: .semibold)); Text("Private").font(.system(size: 10, weight: .medium)) }
                .foregroundStyle(.green.opacity(0.9)).padding(.horizontal, 9).frame(height: 22).background(Capsule().fill(Color.green.opacity(0.12)))
                .help("Questions asked here are not kept in the agent's memory or diary, unlike what you say to Ghost by voice or on the dashboard.")
                .accessibilityLabel("Private: not kept in the agent's memory")
            if !chat.exchanges.isEmpty {
                Button { chat.clear() } label: { Image(systemName: "square.and.pencil") }.buttonStyle(RoundButton()).keyboardShortcut("n", modifiers: .command)
                    .help("New: forget this conversation and its pictures (⌘N)").accessibilityLabel("New conversation")
            }
            Button { chat.close() } label: { Image(systemName: "xmark") }.buttonStyle(RoundButton()).help("Close (Esc)").accessibilityLabel("Close")
        }
    }

    private var conversation: some View {
        ScrollViewReader { p in
            ScrollView {
                VStack(alignment: .leading, spacing: 22) {
                    ForEach(chat.exchanges) { e in ExchangeView(e: e, enlarge: chat.enlarge, voice: chat.voice, show: { chat.pointAt(e, false) }, turn: { chat.turn(e.id, by: $0) }, retry: e.id == chat.exchanges.last?.id && !chat.working ? { chat.retry(e.id) } : nil).id(e.id) }
                }
                Color.clear.frame(height: 1).id("end")
            }
            // it follows the reply only while the reader is at the end: scrolling up stops it, coming back starts it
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

    private var note: String {
        !chat.notice.isEmpty ? chat.notice
            : chat.textOnly ? "This question goes without pictures."
            : chat.pinned != nil ? "The area you marked goes with your question, alone."
            : !chat.previewNote.isEmpty ? chat.previewNote
            : chat.working ? "The next question will show what is on the screen then."
            : chat.preview.isEmpty ? "Taking a picture…"
            : chat.exchanges.isEmpty ? "Goes with your question. Click to enlarge." : "Goes with your next question."
    }

    /// The text the next question is about, with what is asked most in one click.
    private func selected(_ q: String) -> some View {
        VStack(alignment: .leading, spacing: 10) {
            HStack(alignment: .top, spacing: 10) {
                Rectangle().fill(Look.accent).frame(width: 3)
                Text(q.prefix(1200)).font(.system(size: 12)).foregroundStyle(.secondary).lineLimit(chat.exchanges.isEmpty ? 5 : 2).frame(maxWidth: .infinity, alignment: .leading)
                    .accessibilityLabel("Selected text: " + q.prefix(300))
                Button { chat.dropQuote(); chat.choiceChanged() } label: { Image(systemName: "xmark") }.buttonStyle(RoundButton())
                    .help("Forget the text: back to the screen").accessibilityLabel("Forget the text")
            }.fixedSize(horizontal: false, vertical: true)
            if !chat.notice.isEmpty { Text(chat.notice).font(.system(size: 11)).foregroundStyle(.secondary) }
            HStack(spacing: 8) { ForEach(Chat.quicks(), id: \.0) { l, i in Button(l) { chat.quick(l, i) }.buttonStyle(QuickButton()) } }.disabled(chat.working)
        }
        .padding(12)
        .background(RoundedRectangle(cornerRadius: 14, style: .continuous).fill(Color.primary.opacity(0.05)))
    }

    /// What a question would send: large before the first question, one row after it.
    private var preview: some View {
        let small = !chat.exchanges.isEmpty
        return HStack(spacing: 12) {
            if !chat.textOnly { Pictures(shots: chat.preview, height: small ? 34 : 72, enlarge: chat.enlarge) }
            Text(note).font(.system(size: 11)).foregroundStyle(.secondary).lineLimit(small ? 2 : 4).fixedSize(horizontal: false, vertical: true)
            Spacer(minLength: 0)
            if !chat.allowed {
                Button("Allow…") { chat.permission() }.controlSize(.small).help("Open System Settings → Screen & System Audio Recording")
                Button { chat.togglePictures() } label: { Image(systemName: chat.textOnly ? "photo" : "eye.slash") }
                    .buttonStyle(RoundButton(filled: chat.textOnly)).keyboardShortcut("3", modifiers: .command)
                    .help(chat.textOnly ? "Send pictures again (⌘3)" : "Ask the next question without pictures (⌘3)")
                    .accessibilityLabel(chat.textOnly ? "Send pictures" : "Without pictures")
            } else {
                if chat.pinned != nil {
                    Button { chat.pinned = nil; chat.choiceChanged() } label: { Image(systemName: "xmark") }.buttonStyle(RoundButton())
                        .help("Forget the area: back to the window").accessibilityLabel("Forget the area")
                } else {
                    Button { chat.selectArea() } label: { Image(systemName: "viewfinder") }.buttonStyle(RoundButton())
                        .keyboardShortcut("4", modifiers: .command).help("Mark an area of the screen and ask about it alone, sharp (⌘4)").accessibilityLabel("Mark an area")
                }
                Button { chat.togglePictures() } label: { Image(systemName: chat.textOnly ? "photo" : "eye.slash") }
                    .buttonStyle(RoundButton()).keyboardShortcut("3", modifiers: .command)
                    .help(chat.textOnly ? "Send pictures again (⌘3)" : "Ask the next question without pictures (⌘3)")
                    .accessibilityLabel(chat.textOnly ? "Send pictures" : "Without pictures")
            }
        }
        .frame(height: small ? 40 : 90).padding(10)
        .background(RoundedRectangle(cornerRadius: 14, style: .continuous).fill(Color.primary.opacity(0.05)))
    }

    private var question: some View {
        VStack(alignment: .leading, spacing: 6) {
        if let q = chat.queued {
            HStack(spacing: 6) {
                Image(systemName: "text.badge.plus").foregroundStyle(.secondary)
                Text("Asked next: “\(q)”").lineLimit(1).truncationMode(.tail)
                Button { chat.queued = nil } label: { Image(systemName: "xmark.circle.fill") }.buttonStyle(.plain).foregroundStyle(.secondary).accessibilityLabel("Do not ask it")
            }.font(.system(size: 11)).padding(.leading, 6)
        }
        HStack(alignment: .bottom, spacing: 8) {
            TextField(chat.quote != nil ? "Ask about this text" : chat.exchanges.isEmpty ? "Ask about your screen" : "Ask something else", text: $chat.draft, axis: .vertical)
                .textFieldStyle(.plain).font(.system(size: 15)).lineLimit(1...5).focused($typing).padding(.vertical, 5)
                .accessibilityLabel("Question")
                .onKeyPress(keys: [.return], phases: .down) { k in
                    guard k.modifiers.contains(.shift) else { return .ignored }
                    NSApp.sendAction(#selector(NSResponder.insertNewlineIgnoringFieldEditor(_:)), to: nil, from: nil)
                    return .handled
                }
                .onKeyPress(keys: [.upArrow], phases: .down) { _ in          // the last question again, in an empty field
                    guard chat.draft.isEmpty, let q = chat.exchanges.last?.question else { return .ignored }
                    chat.draft = q; return .handled
                }
                .onSubmit { chat.ask() }
            if let v = chat.voice {
                Button { v.dictation { t in chat.draft = chat.draft.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty ? t : chat.draft + " " + t; chat.focusTick += 1 } } label: { Image(systemName: "mic.fill") }
                    .buttonStyle(RoundButton()).keyboardShortcut("d", modifiers: .command)
                    .help("Say the question: it is written here, not sent (⌘D)").accessibilityLabel("Say the question")
            }
            if chat.working {
                Button { chat.stop() } label: { Image(systemName: "stop.fill") }.buttonStyle(RoundButton(filled: true))
                    .keyboardShortcut(".", modifiers: .command).help("Stop (⌘.)").accessibilityLabel("Stop")
            }
            if !chat.working || !empty {
                Button { chat.ask() } label: { Image(systemName: "arrow.up") }.buttonStyle(RoundButton(filled: !empty)).disabled(empty || chat.queued != nil)
                    .help(chat.working ? "Ask it when this answer is done (Return)" : "Ask (Return)").accessibilityLabel("Ask")
            }
        }
        .padding(.leading, 14).padding([.trailing, .vertical], 7)
        .background(RoundedRectangle(cornerRadius: 21, style: .continuous).fill(Color.primary.opacity(0.07)))
        .overlay(RoundedRectangle(cornerRadius: 21, style: .continuous).strokeBorder(Color.primary.opacity(0.12)))
        }
    }
}

/// One picture at the size it is sent, or as large as the window allows.
struct Enlarged: View {
    let image: NSImage
    var mark: Point?
    var body: some View { Image(nsImage: image).resizable().aspectRatio(contentMode: .fit)
        .overlay { if let m = mark { GeometryReader { g in RingView(at: CGPoint(x: m.x * g.size.width, y: m.y * g.size.height), label: m.label, size: g.size) } } }
        .frame(maxWidth: .infinity, maxHeight: .infinity).background(Color.black)
        .accessibilityLabel("The picture, enlarged") }
}

/// (An object, not `@State`: that one is a macro now, and its plugin comes only with the full Xcode.)
@MainActor
final class SettingsForm: ObservableObject {
    @Published var address = Settings.address
    @Published var dashboard = Settings.dashboard
    @Published var talkKey = Settings.talkKey
    @Published var output = Settings.output
    @Published var key = Settings.key
    @Published var words = Settings.hiddenWords.joined(separator: ", ")
    @Published var apps = Settings.userHidden
    @Published var hotKey = Settings.hotKey
    @Published var atLogin = Settings.atLogin
    var shownAgain: Set<String> = []
    @Published var problem = ""
}

struct SettingsView: View {
    @ObservedObject var f: SettingsForm
    let saved: () -> String?          // a problem, or nil
    let close: () -> Void
    var body: some View {
        Form {
            TextField("Agent address", text: $f.address, prompt: Text("http://host:8000"))
            TextField("Dashboard address", text: $f.dashboard, prompt: Text(Settings.interface("", agent: f.address)?.absoluteString ?? "https://host:8080"))
            Text("The dashboard's address is also where voice goes. Empty: the agent's host, port 8080, over https.").font(.caption).foregroundStyle(.secondary)
            SecureField("Agent key", text: $f.key)
            TextField("Never capture windows titled", text: $f.words, axis: .vertical).lineLimit(2...4)
            if f.apps.isEmpty { Text("Password managers are never captured. Add an app from the menu bar while it is in front.").font(.caption).foregroundStyle(.secondary) }
            ForEach(f.apps, id: \.self) { a in
                HStack { Text(a).font(.caption); Spacer(); Button("Capture again") { f.apps.removeAll { $0 == a }; f.shownAgain.insert(a) }.controlSize(.small) }
            }
            Picker("Ask about the screen with", selection: $f.hotKey) { ForEach(Settings.hotKeys.indices, id: \.self) { Text(Settings.hotKeys[$0].name).tag($0) } }
            Picker("Talk with", selection: $f.talkKey) { ForEach(Settings.talkKeys.indices, id: \.self) { Text(Settings.talkKeys[$0].name).tag($0) } }
            Picker("Ghost is heard through", selection: $f.output) { ForEach(Settings.outputs, id: \.id) { Text($0.name).tag($0.id) } }
            Text("Speakers: the microphone hears Ghost's own voice, so nothing is listened to while it reads. Esc or the bar's button stops the reading, and Ghost listens. Headphones: talk over it to stop it. Automatic goes by the output in use. In every mode Esc also stops the listening (nothing is sent) and a request Ghost is working on; for that time other apps do not get the key.").font(.caption).foregroundStyle(.secondary)
            Toggle("Open at login", isOn: $f.atLogin)
            if !f.problem.isEmpty { Label(f.problem, systemImage: "exclamationmark.triangle.fill").font(.caption) }
            HStack { Spacer(); Button("Cancel", action: close).keyboardShortcut(.cancelAction); Button("Save") {
                guard Settings.setKey(f.key) else { f.problem = "The key could not be saved in the Keychain."; return }
                Settings.address = f.address; Settings.dashboard = f.dashboard; Settings.talkKey = f.talkKey; Settings.output = f.output
                Settings.hiddenWords = Settings.words(f.words); Settings.show(f.shownAgain)
                Settings.hotKey = f.hotKey
                if let m = saved() { f.hotKey = Settings.hotKey; f.problem = m; return }
                if f.atLogin != Settings.atLogin, let m = Settings.setAtLogin(f.atLogin) { f.problem = m; return }
                close()
            }.keyboardShortcut(.defaultAction).disabled(Settings.endpoint(f.address) == nil || f.key.isEmpty) }
        }.padding(20).frame(width: 500)
    }
}
