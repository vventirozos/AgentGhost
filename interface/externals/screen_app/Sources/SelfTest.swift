import AVFoundation
import AppKit
import JavaScriptCore
import SwiftUI

/// `Ghost AI --self-test [--ask picture.jpg "question" …] [--render out.png]`: no screen is captured.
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

        box.inScreenshots = false; let out = box.sharingType
        box.inScreenshots = true; let inside = box.sharingType
        box.inScreenshots = false
        check("the box is in screenshots only while that is switched on", out == .none && inside == .readOnly && box.sharingType == .none)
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
        check("a step taken back", Wire.parse(#"data: {"ghost":{"progress":{"seq":3,"gone":true}}}"#) == .step("")
              && VoiceWire.parse(#"data: {"ghost":{"progress":{"seq":3,"gone":true}}}"#) == [.step("")])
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
        let md = Reply.blocks("Plan:\n\n| id | cost |\n|---|--:|\n| 1 | 0.5 |\n| 2 | 9 |\n\n1. first\n  - inner\n> note\n---\nend\n```sql\nselect 1")
        check("tables, lists, quotes, rules, a code block still being written", md.map(\.kind) == [.text, .table([["id", "cost"], ["1", "0.5"], ["2", "9"]]),
              .item("1.", 0), .item("•", 1), .quote, .rule, .text, .code("sql")] && md.last?.text == "select 1")
        check("a line with a bar is not a table", Reply.blocks("a | b\nc").map(\.kind) == [.text] && Reply.blocks("a | b\n---").map(\.kind) == [.text, .rule])
        let big = Data(repeating: 1, count: 2_000_000)
        func heavy(_ n: Int, done: Bool = true) -> Exchange {
            Exchange(question: "q", shots: (0..<n).map { _ in (Shot(at: now, app: "a", title: "", jpeg: big, small: []), "now") }, answer: done ? "a" : "", done: done)
        }
        let chatBig = [heavy(2), heavy(2), heavy(4, done: false)]
        check("pictures are limited by size too, the newest always go", Wire.withPictures(chatBig) == [chatBig[2].id])
        let whole = Shot(at: now, app: "Editor", title: "a.py", jpeg: Data(), small: [], whole: true)
        check("a picture of the whole screen says so", whole.caption(now: now) == "now · whole screen, Editor — a.py in front"
              && Shot(at: now, app: "Screen", title: "", jpeg: Data(), small: [], whole: true).caption(now: now) == "now · whole screen")
        check("why a window is left out", ScreenError.hiding(win(1, 1, "My Bank")).errorDescription?.contains("title contains “bank”") == true
              && ScreenError.hiding(win(1, 1, "x", "com.apple.Passwords")).errorDescription?.contains("never-capture list") == true)
        let rc = Chat(watcher: Watcher())
        rc.exchanges = [Exchange(question: "first", shots: [], answer: "", error: "Can't reach the agent", done: true)]
        Settings.address = ""; rc.retry(rc.exchanges[0].id)
        rc.draft = "half typed"
        check("without an address a failed question stays, and so does what is typed", rc.exchanges.count == 1 && rc.exchanges[0].question == "first" && rc.draft == "half typed" && !rc.working)
        rc.queued = "and the next one?"; rc.watcher.forget()
        check("a question that waited goes back to the field, behind what is typed", rc.queued == nil && rc.draft == "half typed\nand the next one?")
        Settings.address = "my-agent.example"

        let fitted = Pixels.fit(CGSize(width: 5120, height: 2880))
        check("a question's picture is as large as the model reads, never enlarged",
              fitted.width * fitted.height <= Pixels.budget && fitted.width > 2300 && abs(fitted.width / fitted.height - 16 / 9) < 0.01
              && Pixels.fit(CGSize(width: 800, height: 600)) == CGSize(width: 800, height: 600))
        check("an area's corners, from the bottom left to the top left", AreaPicker.topLeft(NSRect(x: 10, y: 100, width: 50, height: 20), mainHeight: 1000) == CGRect(x: 10, y: 880, width: 50, height: 20))
        let area = Shot(at: now, app: "Screen", title: "", jpeg: Data([9]), small: [], area: true)
        let areaNow = Shot(at: Date(), app: "Screen", title: "", jpeg: Data([9]), small: [UInt8](repeating: 3, count: 100), area: true)
        check("a marked area says so, a display by name", area.caption(now: now) == "now · an area of the screen"
              && Shot(at: now, app: "Screen", title: "LG UltraFine", jpeg: Data(), small: [], whole: true).caption(now: now) == "now · whole screen (LG UltraFine)")
        let ec = Chat(watcher: Watcher())
        for (a, l) in [(200.0, 0), (100, 90), (30, 250)] {      // (browsing looks at the real clock)
            ec.watcher.recent.add(Shot(at: Date().addingTimeInterval(-a), app: "Editor", title: "a.py", jpeg: Data([1, 2]), small: [UInt8](repeating: UInt8(l), count: 100)))
        }
        ec.show(areaNow)
        check("a marked area goes alone", ec.preview.count == 1 && ec.preview[0].shot.area)
        ec.browse(); let two = ec.earlier.count
        ec.toggle(ec.earlier[0].id); ec.show(shot(0, 7))
        guard two == 3 else { check("the kept pictures can be browsed", false); return 1 }
        check("chosen earlier pictures go as chosen, with now", two == 3 && ec.preview.map(\.shot.small[0]) == [0, 7])
        ec.toggle(ec.earlier[0].id); ec.show(Shot(at: Date(), app: "Editor", title: "a.py", jpeg: Data([8]), small: [UInt8](repeating: 8, count: 100)))
        check("browsing with nothing ticked sends only the picture of now", ec.preview.map(\.shot.small[0]) == [8])
        ec.queued = "later"; ec.pinned = areaNow
        ec.target = .window(42); ec.closed()
        check("closing the box forgets the choices", ec.target == .front && ec.attached.isEmpty && !ec.browsing && ec.earlier.isEmpty && ec.pinned == nil && ec.queued == nil)
        var many2 = Recent(); for i in 0..<20 { many2.add(Shot(at: Date().addingTimeInterval(Double(-200 + i * 9)), app: "a", title: "", jpeg: Data([1]), small: [UInt8](repeating: UInt8(i * 12), count: 100))) }
        ec.watcher.recent = many2; ec.browse(); ec.earlier.forEach { ec.toggle($0.id) }
        check("only so many earlier pictures can be chosen", ec.earlier.count > Chat.mostChosen && ec.attached.count == Chat.mostChosen)
        ec.queued = "x"; ec.watcher.forget()
        check("forgetting drops a question waiting its turn", ec.queued == nil)
        ec.watcher.recent = Recent()
        for (a, l) in [(200.0, 0), (100, 90), (30, 250)] {
            ec.watcher.recent.add(Shot(at: Date().addingTimeInterval(-a), app: "Editor", title: "a.py", jpeg: Data([1, 2]), small: [UInt8](repeating: UInt8(l), count: 100)))
        }
        ec.browse(); if ec.earlier.count > 1 { ec.toggle(ec.earlier[1].id) }; ec.pinned = area; ec.watcher.forget()
        check("forgetting drops the area and the chosen ones", ec.pinned == nil && ec.attached.isEmpty && ec.earlier.isEmpty)
        check("the keys to open the box are all different", Set(Settings.hotKeys.map { "\($0.code)/\($0.mods)" }).count == Settings.hotKeys.count)
        let plainIcon = Look.menuBar(paused: false).tiffRepresentation, dotIcon = Look.menuBar(paused: false, dot: true).tiffRepresentation
        check("a waiting answer shows on the ghost", plainIcon != dotIcon)

        // ----- voice -----
        check("the dashboard is found from the agent's address", Settings.interface("", agent: "my-agent.example")?.absoluteString == "https://my-agent.example:8080")
        check("a typed dashboard address is kept", Settings.interface("http://h:9000/dash?key=x", agent: "a")?.absoluteString == "http://h:9000" && Settings.interface("h", agent: "")?.absoluteString == "https://h:8080" && Settings.interface("", agent: "") == nil)
        check("the dashboard link carries the key", VoiceWire.dashboard(base: URL(string: "https://h:8080")!, key: "k y")?.absoluteString == "https://h:8080/dash?key=k%20y")
        do {
            let bt = kAudioDeviceTransportTypeBluetooth, own = kAudioDeviceTransportTypeBuiltIn, usb = kAudioDeviceTransportTypeUSB, dp = kAudioDeviceTransportTypeDisplayPort
            check("wireless earphones and a USB headset are for the ears", !Devices.loud(transport: bt, source: 0, name: "Somebody’s AirPods Pro") && !Devices.loud(transport: usb, source: 0, name: "Desk USB Headset"))
            check("the jack may hold loudspeakers, whatever macOS calls it", Devices.loud(transport: own, source: 0x6864706E, name: "External Headphones") && Devices.loud(transport: own, source: 0, name: "External Headphones"))
            check("the Mac's speakers, a display, a wireless speaker and an unknown USB output fill the room", Devices.loud(transport: own, source: 0x6973706B, name: "MacBook Pro Speakers") && Devices.loud(transport: dp, source: 0, name: "Wide Display")
                  && Devices.loud(transport: bt, source: 0, name: "Kitchen Speaker") && Devices.loud(transport: bt, source: 0, name: "Boom 3") && Devices.loud(transport: usb, source: 0, name: "USB Audio Device"))
        }
        do {
            let b = URL(string: "https://h:8080")!
            let byTask = VoiceWire.cancelRequest(task: "523877b7-b3ba-449a-a89f-008e2ea3a2e7", turn: "ad437884", base: b, key: "k")
            let byTurn = VoiceWire.cancelRequest(task: "", turn: "ad437884", base: b, key: "k")
            check("a request is stopped by the interface's task id, not the agent's short one", byTask?.url?.absoluteString == "https://h:8080/api/chat/cancel/523877b7-b3ba-449a-a89f-008e2ea3a2e7")
            check("without a task id the agent's own id goes to the turn route", byTurn?.url?.path == "/api/turn/cancel" && String(decoding: byTurn?.httpBody ?? Data(), as: UTF8.self).contains("ad437884"))
            func ans(_ t: String) -> Data { Data(t.utf8) }
            check("a stop counts only when the agent says it stopped", VoiceWire.stopped(code: 200, body: ans(#"{"status":"cancelled","agent":{"cancelled":true}}"#))
                  && !VoiceWire.stopped(code: 200, body: ans(#"{"status":"cancelled","agent":{"cancelled":false,"error":"busy"}}"#)) && !VoiceWire.stopped(code: 500, body: ans("{}")))
            check("a request that had just finished is as good as stopped; an unknown one is not", VoiceWire.stopped(code: 404, body: ans(#"{"error":"not_found_or_done"}"#)) && !VoiceWire.stopped(code: 404, body: ans(#"{"detail":"Not Found"}"#)))
            check("with no id at all nothing is sent", VoiceWire.cancelRequest(task: "", turn: "", base: b, key: "k") == nil)
        }
        // Stop reaches the agent, and a spoken reply is acknowledged: against a made-up agent on a port of its own
        if let fake = FakeAgent() {
            let here = "http://127.0.0.1:\(fake.port)", chatURL = URL(string: here + "/api/chat")!
            func settle(_ until: () -> Bool) async { for _ in 0..<40 where !until() { try? await Task.sleep(for: .milliseconds(50)) } }
            let ra = try! Wire.request(url: chatURL, key: "k", session: "s", chat: [ex("one", 0, "", done: false)])
            let rb = try! Wire.request(url: chatURL, key: "k", session: "s", chat: [ex("one", 0, "", done: false)])
            let ia = ra.value(forHTTPHeaderField: "X-Request-ID") ?? "", ib = rb.value(forHTTPHeaderField: "X-Request-ID") ?? ""
            check("a screen question goes under a name of its own", ia.count == 16 && ia.allSatisfy { $0.isHexDigit } && ia != ib)
            check("a test turn is expected under the name the agent gives it", Wire.expected("ab12", origin: "probe") == "probe-ab12" && Wire.expected("ab12", origin: nil) == "ab12" && Wire.expected("probe-ab12", origin: "Probe") == "probe-ab12")
            var names: [String] = [], words = ""
            await Wire.ask(ra, named: { names.append($0) }) { e in if case .text(let t) = e { words += t } }
            check("the agent's name for the turn is read from the stream, once", names == ["probe-ab12"] && words == "Hi there")
            check("the made-up agent got the name with the question", fake.seen("POST /api/chat").first?.head.lowercased().contains("x-request-id: " + ia) == true)
            let c2 = Chat(watcher: Watcher()), q = UUID()
            c2.tellStop = { n, r in await Wire.cancel(turn: n, reported: r, chat: chatURL, key: "k") }
            c2.stop(); try? await Task.sleep(for: .milliseconds(150))
            check("Stop with no question under way asks nothing of the agent", fake.seen("POST /api/turn/cancel").isEmpty)
            c2.began(q, turn: "ab12"); c2.named(UUID(), "other"); c2.named(q, "probe-ab12"); c2.stop()
            await settle { !fake.seen("POST /api/turn/cancel").isEmpty }
            let stops = fake.seen("POST /api/turn/cancel")
            check("Stop tells the agent, by the name the agent gave", stops.count == 1 && stops[0].body.contains(#""request_id":"probe-ab12""#) && stops[0].head.lowercased().contains("x-ghost-key: k"))
            try? await Task.sleep(for: .milliseconds(100))
            check("an agent that stopped leaves no warning", c2.notice.isEmpty && c2.turn == nil)
            c2.stop(); try? await Task.sleep(for: .milliseconds(150))
            check("a second Stop asks nothing more", fake.seen("POST /api/turn/cancel").count == 1)
            c2.began(q, turn: "refuses"); c2.named(q, "refuses"); c2.stop()
            await settle { !c2.notice.isEmpty }
            check("an agent that did not stop is said to work on", c2.notice == "The agent could not be told to stop: it may work on.")
            c2.notice = ""; c2.began(q, turn: "gone"); c2.stop()                 // (never named by the agent)
            await settle { !c2.notice.isEmpty }
            check("an unknown turn under a name the agent never confirmed is not called stopped", c2.notice == Chat.notStopped)
            c2.notice = ""; c2.began(q, turn: "x"); c2.named(q, "gone"); c2.stop()
            await settle { fake.seen("POST /api/turn/cancel").count == 4 }; try? await Task.sleep(for: .milliseconds(100))
            check("a turn the agent named and no longer runs had finished: no warning", fake.seen("POST /api/turn/cancel").count == 4 && c2.notice.isEmpty)
            c2.began(q, turn: "y"); c2.ended(q); c2.stop(); try? await Task.sleep(for: .milliseconds(150))
            check("after the reply ended Stop asks nothing", fake.seen("POST /api/turn/cancel").count == 4)
            func ans(_ t: String) -> Data { Data(t.utf8) }
            check("the agent's verdict on a stop", Wire.stopped(code: 200, body: ans(#"{"cancelled":true}"#), reported: false) && !Wire.stopped(code: 200, body: ans(#"{"cancelled":false}"#), reported: true)
                  && !Wire.stopped(code: 403, body: ans("{}"), reported: true) && !Wire.stopped(code: 0, body: Data(), reported: true))

            func spoken(_ world: String) async -> [VoiceWire.Event] {
                var got: [VoiceWire.Event] = []
                await VoiceWire.chat([["role": "user", "content": "hi"]], session: "s", base: URL(string: here + "/" + world)!, key: "k") { got.append($0) }
                return got
            }
            let whole = await spoken("whole")
            await settle { !fake.seen("POST /whole/api/chat/ack/").isEmpty }
            let acks = fake.seen("POST /whole/api/chat/ack/")
            check("a spoken reply received whole is acknowledged, once, by the interface's task id", whole.last == .finished && whole.contains(.text(" there"))
                  && acks.count == 1 && acks[0].line.hasPrefix("POST /whole/api/chat/ack/task-7 ") && acks[0].head.lowercased().contains("x-ghost-key: k"))
            let cut = await spoken("cut"); try? await Task.sleep(for: .milliseconds(300))
            check("a reply that was cut off is not acknowledged", cut.last == .failed("The reply was cut off.") && fake.seen("POST /cut/api/chat/ack/").isEmpty)
            let nameless = await spoken("nameless"); try? await Task.sleep(for: .milliseconds(300))
            check("without a task id nothing is acknowledged", nameless.last == .finished && fake.seen("POST /nameless/api/chat/ack").isEmpty)
            check("a task id that is not an id is not put in an address", VoiceWire.ackRequest(task: "../x", base: URL(string: here)!, key: "k") == nil && VoiceWire.ackRequest(task: "", base: URL(string: here)!, key: "k") == nil)
            fake.stop()
        } else { check("a made-up agent could be started on this Mac", false) }
        check("a stream line gives the id and the text", VoiceWire.parse(#"data: {"id":"chatcmpl-ab12","choices":[{"delta":{"content":"Hi"}}]}"#) == [.id("ab12"), .text("Hi")])
        check("progress, retract, the end and errors are told apart", VoiceWire.parse(#"data: {"ghost":{"progress":{"label":"Searching"}}}"#) == [.step("Searching")]
              && VoiceWire.parse(#"data: {"ghost":{"retract":true}}"#) == [.retract] && VoiceWire.parse("data: [DONE]") == [.finished]
              && VoiceWire.parse(#"data: {"ghost":{"reasoning_unparsed":true}}"#) == [.unparsed]
              && VoiceWire.parse(#"data: {"error":{"message":"no"}}"#) == [.failed("no")] && VoiceWire.parse(": keep-alive").isEmpty)
        var wav = Data()
        let head: [UInt8] = [16, 0, 0, 0, 1, 0, 1, 0, 0xC0, 0x5D, 0, 0, 0x80, 0xBB, 0, 0, 2, 0, 16, 0], samples: [UInt8] = [0, 0, 0xFF, 0x7F, 0, 0x80, 0, 0x40]
        for part in [Data("RIFF".utf8), Data([44, 0, 0, 0]), Data("WAVEfmt ".utf8), Data(head), Data("data".utf8), Data([8, 0, 0, 0]), Data(samples)] { wav.append(part) }
        let clip = Speaker.clip(wav)
        check("a clip of the speech service is read", clip?.frameLength == 4 && clip?.format.sampleRate == 24000 && abs((clip?.floatChannelData?[0][1] ?? 0) - 1) < 0.001 && clip?.floatChannelData?[0][2] == -1)
        check("anything else is no clip", Speaker.clip(Data("hello".utf8)) == nil && Speaker.clip(Data()) == nil)
        if let f = AVAudioFormat(standardFormatWithSampleRate: 48000, channels: 2), let b = AVAudioPCMBuffer(pcmFormat: f, frameCapacity: 48000) {
            b.frameLength = 48000
            for ch in 0..<2 { for i in 0..<48000 { b.floatChannelData![ch][i] = 0.5 * sin(Float(i) * 0.05) } }
            let frames = Chunker(from: f).take(b), loud = frames.first.map { $0.map { $0 * $0 }.reduce(0, +) / Float($0.count) } ?? 0
            check("a second of the microphone becomes frames of 512 at 16 kHz", (29...31).contains(frames.count) && frames.allSatisfy { $0.count == 512 } && loud > 0.05)
        } else { check("a sound buffer can be made", false) }
        check("a tone for listening exists", Speaker.tone([660, 990])?.frameLength ?? 0 > 10000)
        check("the tone of a failure has room for its three notes", Speaker.tone([440, 349, 262], loud: 0.05)?.frameLength ?? 0 > 18000)
        let status = VoiceWire.taken(Data(#"{"path":"status","reply":"Still checking the second disk."}"#.utf8)), queued = VoiceWire.taken(Data(#"{"path":"queue","reply":"later"}"#.utf8))
        check("a question about the work gives its answer, and only that", status == ("status", "Still checking the second disk.") && queued == ("queue", "") && VoiceWire.taken(Data(#"{"path":"status"}"#.utf8)).reply == "Still working.")
        check("the Mac's devices are listed", !Devices.all().contains { $0.uid.isEmpty } && Devices.chosen("no-such-device", input: true, among: Devices.all()) == nil)
        let home = URL(string: "https://my-agent.example:8080/dash")!
        check("the dashboard window keeps to the dashboard", DashboardView.Guide.outside(URL(string: "https://example.org/x"), home: home) && DashboardView.Guide.outside(URL(string: "https://my-agent.example/x"), home: home)
              && !DashboardView.Guide.outside(URL(string: "https://my-agent.example:8080/api/x"), home: home) && !DashboardView.Guide.outside(URL(string: "blob:abc"), home: home))
        check("a reply as one line loses its formatting", VoiceBarView.line("The ferry leaves at **9:40**.\n\n- Tickets: `kiosk`\n- No Sundays") == "The ferry leaves at 9:40. · Tickets: kiosk · No Sundays")
        let bar = Voice(); var told: [Bool] = []
        bar.onActive = { told.append(bar.active) }
        bar.pose(.off, said: "q", reply: "a"); bar.open = true
        let opened = told; bar.stopNow()
        check("the bar's button closes the written reply, and the app is told", opened == [true] && told == [true, false] && !bar.open && !bar.active)
        bar.pose(.off, said: "q", reply: "a"); bar.readAloud("")
        check("reading a screen answer aloud does not offer the voice conversation's reply", bar.aside && !bar.open)
        let ev = Voice(); var keys: [Bool] = []
        ev.onEsc = { keys.append($0) }
        ev.pose(.off, working: true, said: "q"); ev.open = true          // (opening it looks at everything again)
        let taken = keys; ev.esc()
        check("Esc is Ghost's while it works on a request, stops the request, and is given back", taken == [true] && !ev.working && keys == [true, false] && ev.note == "Stopped.")
        ev.esc()
        check("Esc with nothing going on changes nothing", keys == [true, false] && !ev.working)
        // listening, with the real rules and a microphone that is nobody: Esc gives it up, and nothing is sent
        let was = (Settings.keyForCheck, Settings.dashboard)
        Settings.keyForCheck = "k"; Settings.dashboard = "https://ghost.invalid:8080"
        let el = Voice(); var held: [Bool] = []
        el.onEsc = { held.append($0) }
        el.wakeForCheck(); el.talk()
        try? await Task.sleep(for: .milliseconds(300))
        el.open = true; el.open = false                                  // (looks at everything again)
        let listening = el.state == .listening, heldThen = held
        el.esc()
        check("Esc is Ghost's while it listens, ends the listening, and nothing is sent", listening && heldThen == [true] && el.state == .waiting && held == [true, false]
              && el.trace?.contains { $0.hasPrefix("send") } == false)
        Settings.keyForCheck = was.0; Settings.dashboard = was.1
        check("the keys to talk are all different", Set(Settings.talkKeys.map { "\($0.code)/\($0.mods)" }).count == Settings.talkKeys.count)
        // the dashboard's listening rules, in this app: frames in, a request out
        var asked: [String] = [], notes: [String] = []
        let heardNow: @convention(block) (JSValue, Bool) -> JSValue = { _, _ in JSValue(newPromiseResolvedWithResult: ["text": "Hey Ghost, what time is it?", "ended": true], in: JSContext.current()) }
        let mic: @convention(block) () -> String = { "Test Mic" }
        let no: @convention(block) () -> Bool = { false }
        let nothing: @convention(block) () -> Void = {}
        let never: @convention(block) () -> Double = { 0 }
        let empty: @convention(block) () -> String = { "" }
        let flag: @convention(block) (Bool) -> Void = { _ in }
        let sendIt: @convention(block) (String) -> Void = { asked.append($0) }
        let noteIt: @convention(block) (String) -> Void = { notes.append($0) }
        if let rules = Rules(host: ["openMic": mic, "closeMic": nothing, "hear": heardNow, "speaking": no, "sounding": no, "working": no, "wasRead": no, "aloud": empty, "lastReply": empty,
                                    "send": sendIt, "add": sendIt, "note": noteIt, "cancel": nothing, "hush": nothing, "changed": nothing, "retry": nothing, "pause": flag, "duck": flag, "chime": flag, "fell": nothing, "began": never,
                                    "silence": nothing, "mute": nothing, "refused": nothing, "dictating": no]) {
            rules.call("setWake", true)
            func feed(_ ms: Int, _ level: Float) { for _ in 0..<(ms / 32) { rules.frame([Float](repeating: level, count: 512)); rules.call("tick", 0.032) } }
            feed(400, 0.001); let waiting = rules.call("state")?.toString()
            for _ in 0..<3 { feed(288, 0.1); feed(32, 0.002) }
            feed(1500, 0.001)
            check("the rules wait for the phrase and send what follows it", waiting == "waiting" && asked == ["What time is it?"] && rules.problem.isEmpty)
            let s = rules.speech("Here is **the plan**. First, open `a.py` and", first: false, final: false)
            check("a reply is cut into sentences to read", s.chunks == ["Here is the plan."] && s.rest.contains("First"))
            check("what is shown is said: signs take no words along", rules.speech("Load is < 4 now, and memory is > 80% in max_load.", first: false, final: true).chunks == ["Load is less than 4 now, and memory is more than 80% in max load."])
            check("a table is announced", rules.speech("| a | b |\n|---|---|\n| 1 | 2 |", first: false, final: true).chunks == ["The table is on the screen."])
            check("the end of a reply is read whole", rules.speech("Done. See you.", first: false, final: true).chunks == ["Done.", "See you."])
        } else { check("the listening rules load (GHOST_AI_RULES names them outside the app)", false) }

        let args = CommandLine.arguments
        if let i = args.firstIndex(of: "--render"), args.count > i + 1 { render(args[i + 1]) }
        if let i = args.firstIndex(of: "--voice"), args.count > i + 1 { if await !voiceCheck(Array(args[(i + 1)...])) { bad += 1 } }
        if let i = args.firstIndex(of: "--ask"), args.count > i + 2 { if await !ask(args[i + 1], Array(args[(i + 2)...])) { bad += 1 } }
        print(bad == 0 ? "all passed" : "\(bad) failed")
        return bad == 0 ? 0 : 1
    }

    /// `--voice a.wav [pause b.wav …]`: recordings (16 kHz mono 16-bit) as the microphone, in real time, against the
    /// real services (GHOST_AI_DASH and GHOST_SCREEN_KEY). Nothing is played: every clip only takes its time. A number
    /// between two files is the silence in seconds; `during` plays the next file while the reply is read.
    private static func voiceCheck(_ items: [String]) async -> Bool {
        let env = ProcessInfo.processInfo.environment
        guard let dash = env["GHOST_AI_DASH"], let key = env["GHOST_SCREEN_KEY"] else { print("FAIL  --voice needs GHOST_AI_DASH and GHOST_SCREEN_KEY"); return false }
        Settings.keyForCheck = key; Settings.dashboard = dash; Settings.wake = false; Settings.speak = true
        let v = Voice(); v.start(); v.wakeForCheck()
        let began = Date(); var n = 0
        func frame(_ f: [Float]) async {
            n += 1; v.feed(f)
            let wait = began.addingTimeInterval(Double(n) * 0.032).timeIntervalSinceNow
            if wait > 0 { try? await Task.sleep(for: .seconds(wait)) } else { await Task.yield() }
        }
        func quiet(_ s: Double) async { for _ in 0..<Int(s / 0.032) { await frame((0..<512).map { _ in Float.random(in: -0.0015...0.0015) }) } }
        await quiet(0.6)
        var during = false
        for item in items {
            if item == "during" { during = true; continue }
            if let s = Double(item) { await quiet(s); continue }
            guard let d = try? Data(contentsOf: URL(fileURLWithPath: item)), let clip = Speaker.clip(d), clip.format.sampleRate == 16000, let p = clip.floatChannelData?[0] else { print("FAIL  no 16 kHz recording:", item); return false }
            if during { let until = Date().addingTimeInterval(60); while !v.speaking, Date() < until { await quiet(0.1) }; await quiet(2.6); during = false }
            else { let until = Date().addingTimeInterval(90); while v.working || v.speaking, Date() < until { await quiet(0.1) } }
            v.trace?.append("said: " + (item as NSString).lastPathComponent)
            var at = 0, loud: Float = 0
            for i in 0..<Int(clip.frameLength) { loud = max(loud, abs(p[i])) }
            let gain = loud > 0 ? 0.35 / loud : 1
            while at + 512 <= Int(clip.frameLength) { await frame((0..<512).map { p[at + $0] * gain }); at += 512 }
            await quiet(1.6)
        }
        let until = Date().addingTimeInterval(90); while v.working || v.speaking, Date() < until { await quiet(0.1) }
        await quiet(0.5)
        for l in v.trace ?? [] { print("   ", l.prefix(150)) }
        print("    state at the end:", v.state.rawValue, v.note)
        return true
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
        if args("--queued") { chat.working = true; chat.queued = "And the one below it?" }
        if args("--marked") { chat.pinned = Shot(at: Date(), app: "Screen", title: "", jpeg: j, small: [], area: true); chat.looking = "Sees: the area you marked"; chat.show(chat.pinned!) }
        let first = args("--with-chat")
        if first {
            chat.exchanges = [
                Exchange(question: "Why does this fail?", shots: [s(140), s(40), s(0)], answer: "The script looks for a column called `amount`, but the file calls it **Amount_EUR**. Change line 8:\n\n```python\ndef total(rows, column=\"Amount_EUR\"):\n```\n\nColumn names are case sensitive.", done: true),
                Exchange(question: "Which query is slowest?", shots: [], answer: "From the plan on screen:\n\n| query | time | rows |\n|---|--:|--:|\n| orders_by_day | 4.2 s | 1.2 M |\n| top_clients | 0.3 s | 50 |\n\n1. Add an index on `orders(created_at)`.\n2. Run `ANALYZE orders;`\n   - then check the plan again\n\n> The sequential scan is the cost.", done: true),
                Exchange(question: "And when is the invoice due?", shots: [], error: "Can't reach the agent: The network connection was lost.", done: true)]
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
        // the menu-bar panel and the voice bar, in two moments each
        func picture<V: View>(_ view: V, _ name: String) {
            let h = NSHostingView(rootView: view.padding(20).background(Color(red: 0.3, green: 0.25, blue: 0.5)))
            h.frame = NSRect(origin: .zero, size: h.fittingSize)
            let win = NSWindow(contentRect: h.frame, styleMask: .borderless, backing: .buffered, defer: false)
            win.contentView = h; h.layoutSubtreeIfNeeded()
            RunLoop.main.run(until: Date().addingTimeInterval(0.3))
            guard let rep = h.bitmapImageRepForCachingDisplay(in: h.bounds) else { return }
            h.cacheDisplay(in: h.bounds, to: rep)
            try? rep.representation(using: .png, properties: [:])?.write(to: URL(fileURLWithPath: path + "." + name + ".png"))
        }
        let voice = Voice(), shell = Shell()
        shell.askKey = "⌃⌥S"; shell.talkKey = "⌃⌥Space"; shell.link = "Connected to your agent"; shell.linked = true; shell.front = ("Editor", "com.example.editor", false)
        voice.pose(.waiting, level: 0.3)
        picture(PopoverView(voice: voice, shell: shell), "popover")
        voice.pose(.listening, left: 0.7, level: 0.4)
        picture(VoiceBarView(voice: voice), "bar-listening")
        voice.pose(.waiting, speaking: true, said: "What time does the ferry leave tomorrow?", reply: "The ferry leaves at 9:40 tomorrow, from pier two.")
        picture(VoiceBarView(voice: voice), "bar-reading")
        voice.pose(.waiting, working: true, said: "What time does the ferry leave tomorrow?")
        picture(VoiceBarView(voice: voice), "bar-working")
        voice.pose(.off, said: "What time does the ferry leave tomorrow?", reply: "The ferry leaves at **9:40** tomorrow, from pier two.\n\n- Tickets: at the kiosk, from 8:30\n- The 11:15 does not run on Sundays\n\nShall I set a reminder?")
        voice.open = true
        picture(VoiceBarView(voice: voice), "bar-open")
        voice.open = false
        voice.pose(.off); voice.note = "Ghost AI may not use the microphone. Switch it on in System Settings → Privacy & Security → Microphone."
        picture(VoiceBarView(voice: voice), "bar-note")
        for (i, paused) in [false, true].enumerated() {              // the menu bar's two pictures, enlarged
            let m = Look.menuBar(paused: paused), big = NSImage(size: NSSize(width: 180, height: 180), flipped: false) { r in NSColor.white.setFill(); r.fill(); m.draw(in: r.insetBy(dx: 9, dy: 9)); return true }
            try? NSBitmapImageRep(data: big.tiffRepresentation!)?.representation(using: .png, properties: [:])?.write(to: URL(fileURLWithPath: path + ".menu\(i).png"))
        }
        print("rendered", Int(v.frame.width), "x", Int(v.frame.height))
    }
    private static func args(_ a: String) -> Bool { CommandLine.arguments.contains(a) }
}

/// A made-up agent and interface on this Mac, on a port the system picks: it keeps what was asked of it.
/// `/api/chat` under any prefix answers a reply stream (`/cut/…` without its end, `/nameless/…` without a task id),
/// `/api/turn/cancel` the agent's verdict by the turn's name, `…/api/chat/ack/<id>` an ok.
final class FakeAgent: @unchecked Sendable {
    struct Asked { let line: String, head: String, body: String }
    let port: Int
    private let fd: Int32, lock = NSLock()
    private var asked: [Asked] = []

    init?() {
        let s = socket(AF_INET, SOCK_STREAM, 0)
        guard s >= 0 else { return nil }
        var a = sockaddr_in()
        a.sin_len = UInt8(MemoryLayout<sockaddr_in>.size); a.sin_family = sa_family_t(AF_INET); a.sin_addr.s_addr = inet_addr("127.0.0.1"); a.sin_port = 0
        var n = socklen_t(MemoryLayout<sockaddr_in>.size)
        let bound = withUnsafeMutablePointer(to: &a) { $0.withMemoryRebound(to: sockaddr.self, capacity: 1) { p in
            bind(s, p, n) == 0 && listen(s, 8) == 0 && getsockname(s, p, &n) == 0 } }
        guard bound else { close(s); return nil }
        fd = s; port = Int(UInt16(bigEndian: a.sin_port))
        Thread.detachNewThread { [self] in while true { let c = accept(s, nil, nil); if c < 0 { return }; serve(c) } }
    }
    func stop() { close(fd) }
    /// The requests whose first line contains this.
    func seen(_ part: String) -> [Asked] { lock.lock(); defer { lock.unlock() }; return asked.filter { $0.line.contains(part) } }

    private func serve(_ c: Int32) {
        defer { close(c) }
        var on: Int32 = 1; setsockopt(c, SOL_SOCKET, SO_NOSIGPIPE, &on, socklen_t(MemoryLayout<Int32>.size))
        var data = Data(), chunk = [UInt8](repeating: 0, count: 65536)
        func more() -> Bool { let n = read(c, &chunk, chunk.count); if n > 0 { data.append(contentsOf: chunk[0..<n]) }; return n > 0 }
        let gap = Data("\r\n\r\n".utf8)
        while data.range(of: gap) == nil { if !more() { return } }
        let cutAt = data.range(of: gap)!
        let head = String(decoding: data[..<cutAt.lowerBound], as: UTF8.self)
        let length = head.components(separatedBy: "\r\n").compactMap { l -> Int? in
            let p = l.split(separator: ":", maxSplits: 1); return p.count == 2 && p[0].lowercased() == "content-length" ? Int(p[1].trimmingCharacters(in: .whitespaces)) : nil }.first ?? 0
        while data.count - cutAt.upperBound < length { if !more() { break } }
        let line = head.components(separatedBy: "\r\n").first ?? "", body = String(decoding: data[cutAt.upperBound...], as: UTF8.self)
        lock.lock(); asked.append(Asked(line: line, head: head, body: body)); lock.unlock()
        let path = line.split(separator: " ").dropFirst().first.map(String.init) ?? ""
        var status = "200 OK", type = "application/json", extra = "", out = #"{"ok":true}"#
        if path.hasSuffix("/api/turn/cancel") {
            if body.contains(#""gone""#) { status = "404 Not Found"; out = #"{"cancelled":false,"error":"no active turn"}"# }
            else if body.contains(#""refuses""#) { out = #"{"cancelled":false,"error":"busy"}"# }
            else { out = #"{"cancelled":true}"# }
        } else if path.hasSuffix("/api/chat") {
            type = "text/event-stream"
            if !path.hasPrefix("/nameless/") { extra = "X-Task-ID: task-7\r\n" }
            out = "data: {\"id\":\"chatcmpl-probe-ab12\",\"choices\":[{\"delta\":{\"content\":\"Hi\"}}]}\n\ndata: {\"id\":\"chatcmpl-probe-ab12\",\"choices\":[{\"delta\":{\"content\":\" there\"}}]}\n\n"
                + (path.hasPrefix("/cut/") ? "" : "data: [DONE]\n\n")
        }
        let reply = Array("HTTP/1.1 \(status)\r\nContent-Type: \(type)\r\n\(extra)Content-Length: \(out.utf8.count)\r\nConnection: close\r\n\r\n\(out)".utf8)
        _ = reply.withUnsafeBytes { write(c, $0.baseAddress, reply.count) }
    }
}
