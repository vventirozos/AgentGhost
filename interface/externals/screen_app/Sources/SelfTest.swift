import AppKit
import SwiftUI

/// `Ghost Screen --self-test [--ask picture.jpg "question" …] [--render out.png]`: no screen is captured.
/// `--ask` uses GHOST_SCREEN_URL and GHOST_SCREEN_KEY and sends each question of one conversation in turn.
@MainActor
enum SelfTest {
    static func run() async -> Int32 {
        var bad = 0
        func check(_ name: String, _ ok: Bool) { if !ok { bad += 1 }; print(ok ? "ok   " : "FAIL ", name) }
        func shot(_ ago: Double, _ level: UInt8, app: String = "Editor", title: String = "a.py") -> Shot {
            Shot(at: Date(timeIntervalSince1970: 1000 - ago), app: app, title: title, jpeg: Data([1, 2]), small: [UInt8](repeating: level, count: 100))
        }
        let now = Date(timeIntervalSince1970: 1000)

        check("a plain address gets the port and path", Settings.endpoint("my-agent.example")?.absoluteString == "http://my-agent.example:8000/api/chat")
        check("https keeps its own port", Settings.endpoint("https://h/x?y=1")?.absoluteString == "https://h/api/chat")
        check("nonsense is no address", Settings.endpoint("  ") == nil && Settings.endpoint("ftp://h") == nil)
        check("password managers are hidden", Settings.isHidden(bundle: "com.apple.Passwords", title: nil))
        check("a title word hides a window", Settings.isHidden(bundle: "x", title: "My BANK — Browser") && !Settings.isHidden(bundle: "x", title: "report.py"))

        func win(_ id: CGWindowID, _ pid: pid_t, _ title: String, _ bundle: String = "browser") -> Win {
            Win(id: id, pid: pid, layer: 0, app: "B", bundle: bundle, title: title, frame: .zero)
        }
        let rule: (String, String) -> Bool = { $0 == "vault" || $1.contains("Bank") }
        let all = [win(1, 7, "News"), win(2, 7, "My Bank"), win(3, 7, ""), win(4, 8, ""), win(5, 9, "x", "vault")]
        check("an app with one hidden title is left out whole", Hidden.pids(all, rule: rule) == [7, 9])
        check("the untitled child of a hidden window is hidden", Hidden.window(all[2], among: all, rule: rule) && !Hidden.window(all[3], among: all, rule: rule))
        check("another window of that app may be shown alone", !Hidden.window(all[0], among: all, rule: rule) && Hidden.window(all[1], among: all, rule: rule))

        // the conversation forgets its pictures with the rest
        let w = Watcher(), c = Chat(watcher: w), before = w.epoch
        c.exchanges = [Exchange(question: "q", shots: [(shot(0, 0), "now")], answer: "a", done: true)]
        w.recent.add(shot(0, 0)); w.forget()
        check("forgetting empties what is remembered", w.recent.shots.isEmpty)
        check("forgetting reaches pictures already sent", c.exchanges[0].shots.isEmpty && c.exchanges[0].answer == "a" && w.epoch == before + 1)

        // the preview lives only while the box is open, and goes with everything else
        let pv = Chat(watcher: Watcher()); var shut = 0
        pv.closeEnlarged = { shut += 1 }
        pv.show(shot(0, 5)); let shown = pv.preview.count
        pv.watcher.forget()
        check("forgetting empties the preview and closes the large picture", shown == 1 && pv.preview.isEmpty && shut == 1)
        pv.watcher.recent.add(shot(40, 0)); pv.watcher.recent.add(shot(20, 200)); pv.show(shot(0, 5))
        check("the preview shows the earlier pictures too", pv.preview.map(\.caption).map { $0.components(separatedBy: " · ")[0] } == ["40 s ago", "20 s ago", "now"])
        pv.closed(); check("closing the box empties the preview", pv.preview.isEmpty && shut == 2)
        func key(_ code: UInt16, _ s: String, _ m: NSEvent.ModifierFlags = []) -> NSEvent {
            NSEvent.keyEvent(with: .keyDown, location: .zero, modifierFlags: m, timestamp: 0, windowNumber: 0, context: nil, characters: s, charactersIgnoringModifiers: s, isARepeat: false, keyCode: code)!
        }
        let box = AskPanel(contentRect: NSRect(x: 0, y: 0, width: 80, height: 40), styleMask: [.nonactivatingPanel, .borderless], backing: .buffered, defer: true)
        var closes = 0; box.isReleasedWhenClosed = false; box.onClose = { closes += 1 }
        box.sendEvent(key(0, "a")); let none = closes
        box.sendEvent(key(53, "\u{1b}")); let esc = closes
        check("Esc and Command-W close, a letter does not", none == 0 && esc == 1 && box.performKeyEquivalent(with: key(13, "w", .command)) && closes == 2)

        check("a key held down closes nothing more", {
            let held = NSEvent.keyEvent(with: .keyDown, location: .zero, modifierFlags: [], timestamp: 0, windowNumber: 0, context: nil, characters: "\u{1b}", charactersIgnoringModifiers: "\u{1b}", isARepeat: true, keyCode: 53)!
            box.sendEvent(held); return closes == 2 }())
        check("Command-W with Caps Lock", box.performKeyEquivalent(with: key(13, "W", [.command, .capsLock])) && closes == 3)

        // the box grows downwards, stays on the screen, and lets go of forgotten pictures
        let gc = Chat(watcher: Watcher())
        let gp = AskPanel(contentRect: .zero, styleMask: [.nonactivatingPanel, .borderless], backing: .buffered, defer: false)
        gp.isReleasedWhenClosed = false; gp.alphaValue = 0.01; gp.show(PanelView(chat: gc))
        gc.forgotten = { DispatchQueue.main.async { gp.show(PanelView(chat: gc)) } }
        func wait(_ ms: Int) async { try? await Task.sleep(for: .milliseconds(ms)) }
        if let v = NSScreen.main?.visibleFrame, v.height > 700 {
            gp.setFrameTopLeftPoint(NSPoint(x: v.minX + 50, y: v.maxY - 20)); gp.orderFrontRegardless(); await wait(300)
            let low = gp.frame
            weak var kept: NSImage?
            autoreleasepool {
                let p = NSImage(size: NSSize(width: 320, height: 180), flipped: false) { r in NSColor.red.setFill(); r.fill(); return true }
                let s = Shot(at: now, app: "a", title: "t", jpeg: NSBitmapImageRep(data: p.tiffRepresentation!)!.representation(using: .jpeg, properties: [:])!, small: [])
                kept = s.image
                gc.exchanges = [Exchange(question: "q", shots: [(s, "now")], answer: "a", done: false)]
            }
            await wait(500); let high = gp.frame, there = kept != nil
            check("the box grows downwards", high.height > low.height + 100 && abs(high.maxY - low.maxY) < 1)
            gc.watcher.forget(); await wait(700)
            check("forgetting reaches a question under way", gc.exchanges[0].shots.isEmpty)
            check("a forgotten picture leaves the memory, the box stays in place", there && kept == nil && abs(gp.frame.maxY - low.maxY) < 1 && gp.frame.height == high.height)
            gc.exchanges = []; await wait(300)
            gp.setFrameOrigin(NSPoint(x: v.minX + 50, y: v.minY + 5))
            gc.exchanges = [Exchange(question: "q", shots: [], answer: "a", done: true)]; await wait(500)
            check("the box does not grow off the screen", gp.frame.height > 600 && gp.frame.minY >= v.minY - 1)
            gp.close()
        } else { print("skip  the box on a screen: none here, or too small") }

        func page(_ amount: String) -> Shot {
            let img = NSImage(size: NSSize(width: 1920, height: 1200), flipped: false) { r in
                NSColor.white.setFill(); r.fill()
                (amount as NSString).draw(at: NSPoint(x: 300, y: 700), withAttributes: [.font: NSFont.systemFont(ofSize: 22), .foregroundColor: NSColor.black]); return true }
            let g = img.cgImage(forProposedRect: nil, context: nil, hints: nil)!
            return Shot(at: now, app: "a", title: "t", jpeg: Pixels.jpeg(g)!, small: Pixels.grey(g))
        }
        check("one changed number is a new picture", page("1,204.50").jpeg != page("9,871.22").jpeg && page("5").jpeg == page("5").jpeg)
        check("one changed word is remembered", Pixels.difference(page("").small, page("FAILED").small) > Pixels.changed)

        var r = Recent()
        for i in 0..<100 { r.add(shot(Double(990 - i * 10), UInt8(i * 2))) }
        check("old pictures are dropped", r.shots.allSatisfy { r.shots.last!.at.timeIntervalSince($0.at) <= Recent.keepSeconds } && r.shots.count <= Recent.keepCount)
        var q = Recent()
        for (a, l) in [(200.0, 0), (150, 0), (100, 90), (60, 180), (30, 250), (1, 10)] { q.add(shot(a, UInt8(l))) }
        check("picks first, middle and last change", q.pick(3, now: now).map { $0.small[0] } == [0, 180, 250])
        check("of two alike the later one is kept", q.pick(9, now: now).first!.at == Date(timeIntervalSince1970: 850))
        check("one picture is the newest", q.pick(1, now: now).map { $0.small[0] } == [250])
        check("the changes since the last question are picked among themselves",
              q.pick(3, now: now, since: Date(timeIntervalSince1970: 860)).map { $0.small[0] } == [90, 180, 250])
        q.expire(Date(timeIntervalSince1970: 1225)); check("old pictures go without a new one", q.shots.map { $0.small[0] } == [180, 250, 10])
        var many = Recent(); for i in 0..<90 { many.add(shot(Double(90 - i), UInt8(i))) }
        check("never more than the limit", many.shots.count == Recent.keepCount && many.shots.last!.small[0] == 89)
        check("none when none are wanted", q.pick(0, now: now).isEmpty)
        check("captions", shot(0, 0).caption(now: now) == "now · Editor — a.py" && shot(45, 0, title: "").caption(now: now) == "45 s ago · Editor" && shot(130, 0).caption(now: now).hasPrefix("2 min ago"))
        check("sizes shrink, never grow", Pixels.fit(CGSize(width: 5120, height: 2880), limit: 1920) == CGSize(width: 1920, height: 1080) && Pixels.fit(CGSize(width: 800, height: 600), limit: 1920) == CGSize(width: 800, height: 600))

        func ex(_ q: String, _ n: Int, _ a: String, done: Bool = true) -> Exchange {
            Exchange(question: q, shots: (0..<n).map { _ in (shot(0, 0), "now") }, answer: a, done: done)
        }
        check("text", Wire.parse(#"data: {"choices":[{"delta":{"content":"hi"}}]}"#) == .text("hi"))
        check("retract", Wire.parse(#"data: {"choices":[{"delta":{}}],"ghost":{"retract":true}}"#) == .retract)
        check("step", Wire.parse(#"data: {"ghost":{"progress":{"label":"Searching"}}}"#) == .step("Searching"))
        check("error", Wire.parse(#"data: {"error":{"message":"busy"}}"#) == .failed("busy"))
        check("no error", Wire.parse(#"data: {"error":null,"choices":[{"delta":{"content":"hi"}}]}"#) == .text("hi"))
        let r1 = try! Wire.request(url: URL(string: "http://h/api/chat")!, key: "k", session: "s", chat: [ex("one", 1, "", done: false)])
        let sent = (try! JSONSerialization.jsonObject(with: r1.httpBody!)) as! [String: Any]
        check("the request says what it is", r1.value(forHTTPHeaderField: "X-Ghost-Screen") == "1" && r1.value(forHTTPHeaderField: "X-Ghost-Key") == "k" && sent["session_id"] as? String == "screen:s"
              && (((sent["messages"] as? [[String: Any]])?.first?["content"] as? [[String: Any]])?.first?["caption"] as? String) == "now")
        check("nothing is cached, no proxy is used", Wire.plain.urlCache == nil && Wire.plain.connectionProxyDictionary?.isEmpty == true && Wire.plain.httpCookieStorage !== HTTPCookieStorage.shared)
        let there = URL(string: "http://elsewhere/")!, hop = HTTPURLResponse(url: there, statusCode: 307, httpVersion: nil, headerFields: nil)!
        let followed = await Wire.NoRedirect().urlSession(.shared, task: URLSession.shared.dataTask(with: there), willPerformHTTPRedirection: hop, newRequest: URLRequest(url: there))
        check("a redirect is not followed", followed == nil)
        let quick = try? await Watcher.within(5) { 7 }
        check("an answer in time passes, a call that hangs is given up", quick == 7)
        let began = Date(), hung = Task { try await Watcher.within(20) { try await Task.sleep(for: .seconds(20)); return 1 } }
        try? await Task.sleep(for: .milliseconds(100)); hung.cancel(); _ = try? await hung.value
        check("Stop does not wait for a hung call", Date().timeIntervalSince(began) < 2)
        do { _ = try await Watcher.within(0.1) { try await Task.sleep(for: .seconds(30)); return 1 }; check("a hung call", false) } catch { check("a hung call", (error as? ScreenError)?.errorDescription == ScreenError.slow.errorDescription) }
        check("end and noise", Wire.parse("data: [DONE]") == .finished && Wire.parse(": keepalive") == nil && Wire.parse("event: error") == nil && Wire.parse("data: {") == nil)

        var m = Wire.messages([ex("one", 4, "A"), ex("broken", 1, ""), ex("two", 0, "B"), ex("three", 2, "", done: false)])
        check("a failed question is left out", m.count == 5 && m[4]["role"] as? String == "user")
        check("pictures come before the words", (m[0]["content"] as? [[String: Any]])?.map { $0["type"] as! String } == ["image_url", "image_url", "image_url", "image_url", "text"])
        m = Wire.messages([ex("one", 6, "A"), ex("two", 5, "B"), ex("three", 4, "", done: false)])
        let old = shot(50, 1), page2 = shot(10, 2), same = shot(0, 1)
        check("the same window again brings only what was seen in between",
              Chat.toSend(same, recent: [], last: old).isEmpty && Chat.toSend(same, recent: [old, page2], last: old).map(\.at) == [page2.at, same.at]
              && Chat.toSend(same, recent: [page2], last: nil).count == 2)
        check("failed questions take no room", Wire.messages([ex("a", 4, "A"), ex("f", 6, ""), ex("g", 6, "")])[0]["content"] is [[String: Any]])
        Settings.hiddenWords = Settings.words("clinic\nincognito, vault ;\r\n bank")
        check("words one per line, or with commas", Settings.hiddenWords == ["clinic", "incognito", "vault", "bank"] && Settings.isHidden(bundle: "x", title: "My Clinic"))
        Settings.hiddenWords = ["bank"]
        Settings.userHidden = ["a", "b", "added.meanwhile"]; Settings.show(["a"])
        check("saving settings un-hides only what was clicked", Settings.userHidden == ["b", "added.meanwhile"])
        Settings.userHidden = ["hidden.app"]
        check("an app the user hid is hidden", Settings.isHidden(bundle: "hidden.app", title: "x") && !Settings.isHidden(bundle: "other.app", title: "x"))
        Settings.defaults.removePersistentDomain(forName: "local.ghost.screen.self-test")
        check("the user's own settings are not touched", Settings.defaults !== UserDefaults.standard)
        check("the end with a carriage return", Wire.parse("data: [DONE]\r") == .finished)
        check("the oldest pictures go first", m[0]["content"] is String && m[2]["content"] is [[String: Any]] && m[4]["content"] is [[String: Any]])
        check("code blocks", Reply.blocks("a\n```py\nx = 1\n```\nb").map(\.code) == [false, true, false])

        let args = CommandLine.arguments
        if let i = args.firstIndex(of: "--render"), args.count > i + 1 { render(args[i + 1]) }
        if let i = args.firstIndex(of: "--ask"), args.count > i + 2 { if await !ask(args[i + 1], Array(args[(i + 2)...])) { bad += 1 } }
        print(bad == 0 ? "all passed" : "\(bad) failed")
        return bad == 0 ? 0 : 1
    }

    private static func ask(_ picture: String, _ questions: [String]) async -> Bool {
        let env = ProcessInfo.processInfo.environment
        guard let url = Settings.endpoint(env["GHOST_SCREEN_URL"] ?? ""), let key = env["GHOST_SCREEN_KEY"],
              let d = try? Data(contentsOf: URL(fileURLWithPath: picture)) else { print("FAIL  --ask needs an address, a key and a picture"); return false }
        var chat: [Exchange] = [], ok = true
        let session = UUID().uuidString
        for (n, q) in questions.enumerated() {
            let s = Shot(at: Date(), app: "Editor", title: "report.py", jpeg: d, small: [])
            chat.append(Exchange(question: q, shots: n == 0 ? [(s, s.caption(now: Date()))] : []))
            let t = Date(); var first: TimeInterval?
            guard let r = try? Wire.request(url: url, key: key, session: session, chat: chat) else { return false }
            await Wire.ask(r) { e in
                switch e {
                case .text(let x): first = first ?? Date().timeIntervalSince(t); chat[n].answer += x
                case .retract: chat[n].answer = ""
                case .failed(let m): chat[n].error = m
                default: break
                }
            }
            chat[n].done = true
            if chat[n].answer.isEmpty { ok = false }
            print(String(format: "\n%@\n  first words %.1f s, all %.1f s %@\n%@", q, first ?? -1, Date().timeIntervalSince(t), chat[n].error, chat[n].answer))
        }
        return ok
    }

    /// The panel with a made-up conversation, as a picture.
    private static func render(_ path: String) {
        let chat = Chat(watcher: Watcher())
        chat.looking = "Sees: Editor"
        let pic = NSImage(size: NSSize(width: 320, height: 180), flipped: false) { r in NSColor.darkGray.setFill(); r.fill(); NSColor.systemTeal.setFill(); NSRect(x: 20, y: 110, width: 170, height: 12).fill(); return true }
        let j = NSBitmapImageRep(data: pic.tiffRepresentation!)!.representation(using: .jpeg, properties: [:])!
        func s(_ ago: Double) -> (Shot, String) { let x = Shot(at: Date().addingTimeInterval(-ago), app: "Editor", title: "report.py", jpeg: j, small: []); return (x, x.caption(now: Date())) }
        chat.show(s(0).0)
        let first = args("--with-chat")
        if first {
            chat.exchanges = [
                Exchange(question: "Why does this fail?", shots: [s(140), s(40), s(0)], answer: "The script looks for a column called `amount`, but the file calls it **Amount_EUR**. Change line 8:\n\n```python\ndef total(rows, column=\"Amount_EUR\"):\n```\n\nColumn names are case sensitive.", done: true),
                Exchange(question: "And when is the invoice due?", shots: [], status: "Reading the screen…")]
        }
        let v = NSHostingView(rootView: PanelView(chat: chat).background(Color(nsColor: .windowBackgroundColor)))
        v.frame = NSRect(origin: .zero, size: v.fittingSize)
        let w = NSWindow(contentRect: v.frame, styleMask: .borderless, backing: .buffered, defer: false)
        w.contentView = v
        v.layoutSubtreeIfNeeded()
        RunLoop.main.run(until: Date().addingTimeInterval(0.4))
        guard let rep = v.bitmapImageRepForCachingDisplay(in: v.bounds) else { return }
        v.cacheDisplay(in: v.bounds, to: rep)
        try? rep.representation(using: .png, properties: [:])?.write(to: URL(fileURLWithPath: path))
        for (i, paused) in [false, true].enumerated() {              // the menu bar's two pictures, enlarged
            let m = Look.menuBar(paused: paused), big = NSImage(size: NSSize(width: 180, height: 180), flipped: false) { r in NSColor.white.setFill(); r.fill(); m.draw(in: r.insetBy(dx: 9, dy: 9)); return true }
            try? NSBitmapImageRep(data: big.tiffRepresentation!)?.representation(using: .png, properties: [:])?.write(to: URL(fileURLWithPath: path + ".menu\(i).png"))
        }
        print("rendered", Int(v.frame.width), "x", Int(v.frame.height))
    }
    private static func args(_ a: String) -> Bool { CommandLine.arguments.contains(a) }
}
