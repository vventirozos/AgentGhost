import AppKit
import SwiftUI
@preconcurrency import WebKit

/// The app shows the dashboard's own page (`/dash?view=…`) in three places: the conversation without the cloud in a window,
/// and in the voice window the cloud alone, over only what was said. What the page can show, they show, with nothing built twice.
enum PageKind: String { case chat, cloud, reply }

/// What the page tells the app (dash/dom.js: `app`).
enum PageWord: Equatable {
    case shows(String), reads(Bool), talk, quiet, chat, tall(Double), picture(Data, String), pdf(String)
    case gone                                       // (never from the page) it could not be opened
    static func parse(_ body: Any) -> PageWord? {
        guard let o = body as? [String: Any] else { return nil }
        if let s = o["sid"] as? String, PageWord.name(s) { return .shows(s) }
        if let r = o["reading"] as? Bool { return .reads(r) }
        if let t = o["tall"] as? Double, t.isFinite, t >= 0 { return .tall(t) }
        if let p = o["pdf"] as? String { return Media.own(p, base: nil).map { .pdf($0) } }
        if let u = o["picture"] as? String, u.hasPrefix("data:"), u.utf8.count < Media.most * 2, let c = u.firstIndex(of: ","), let d = Data(base64Encoded: String(u[u.index(after: c)...])) { return .picture(d, o["name"] as? String ?? "Picture") }
        if o["talk"] as? Bool == true { return .talk }
        if o["quiet"] as? Bool == true { return .quiet }
        if o["chat"] as? Bool == true { return .chat }
        return nil
    }
    /// A conversation's name goes into a script: nothing but letters, digits, "-" and "_".
    static func name(_ s: String) -> Bool { !s.isEmpty && s.count <= 64 && s.allSatisfy { $0.isASCII && ($0.isLetter || $0.isNumber || $0 == "-" || $0 == "_") } }
}

/// The chat window, the two pages inside the voice window, what they tell each other, and the voice part between them.
@MainActor final class Pages {
    private(set) var chat: PageWindow?, cloud: Page?, reply: Page?      // cloud, reply: the pages inside the voice window
    private var reading: Set<PageKind> = [], document: String?               // document: a PDF for the chat window that is still opening
    private(set) var shows = ""                         // the conversation in the chat window
    private var replies = ""                            // the one in the voice window: the cloud over it shows the same
    private var sounded = false                         // the cloud was told of a sound
    private let voice: Voice
    var settings: () -> Void = {}
    var talk: () -> Void, heard: (PageKind, PageWord) -> Void = { _, _ in }
    init(voice: Voice) {
        self.voice = voice; talk = { voice.talk() }
        voice.onTick = { [weak self] in self?.sound() }
        voice.onHush = { [weak self] in self?.chat?.hush(); self?.reply?.hush() }
        voice.onStop = { [weak self] in (self?.chat ?? self?.cloud ?? self?.reply)?.stop() }
        voice.onOpen = { [weak self] in self?.openReply(); self?.openCloud() }
        voice.onCloud = { [weak self] in self?.openChat() }
        voice.onAsked = { [weak self] id in guard let self else { return }; if self.voice.open { self.openReply() }; self.reply?.follow(id); if self.voice.mini { self.cloud?.follow(id) } }
        voice.onClear = { [weak self] in self?.reply?.wipe() }
    }
    /// The conversation. While it is open the app has a Dock icon and a place in ⌘Tab.
    func openChat() {
        if chat == nil {
            guard let url = address(.chat) else { settings(); return }
            chat = PageWindow(.chat, url: url, said: { [weak self] w in self?.told(.chat, w) }, closed: { [weak self] in
                guard let self else { return }
                self.chat = nil; self.shows = ""; self.document = nil; self.reads(.chat, false)
                NSApp.setActivationPolicy(.accessory)
            })
            NSApp.setActivationPolicy(.regular)
        }
        guard let chat else { return }
        NSApp.activate(ignoringOtherApps: true); chat.front()
    }
    /// The cloud: the top part of the voice window, shown and hidden with it. Kept like the reply under it: a page nobody sees draws nothing.
    private func openCloud() {
        guard voice.cloudOn, let url = address(.cloud) else { dropCloud(); return }
        if let c = cloud, c.url == url { return }
        dropCloud()
        cloud = Page(.cloud, url: url, said: { [weak self] w in self?.told(.cloud, w) }); voice.cloud = cloud
    }
    private func dropCloud() { cloud?.end(); cloud = nil; voice.cloud = nil }
    /// The panel's switch. Off: the page is ended and given back, with the graphics memory it held, and is not loaded again until it is switched on.
    func toggleCloud() {
        guard address(.cloud) != nil else { settings(); return }
        voice.cloudOn.toggle(); openCloud()
        if voice.cloudOn, !voice.open { voice.show() }
    }
    /// The written reply is the page too. Made when the voice window is first opened, and kept: a page nobody sees asks for nothing.
    private func openReply() {
        guard let url = address(.reply) else { dropReply(); return }
        if let r = reply, r.url == url { return }
        dropReply()
        reply = Page(.reply, url: url, said: { [weak self] w in self?.told(.reply, w) })
    }
    private func dropReply() { reply?.end(); reply = nil; replies = ""; voice.page = nil; voice.pageTall = 0; reads(.reply, false) }
    private func reads(_ kind: PageKind, _ on: Bool) { if on { reading.insert(kind) } else { reading.remove(kind) }; voice.pageReads = !reading.isEmpty }
    private func address(_ kind: PageKind) -> URL? {
        guard let base = Settings.interfaceURL, !Settings.key.isEmpty else { return nil }
        return VoiceWire.dashboard(base: base, key: Settings.key, view: kind)
    }
    private func told(_ kind: PageKind, _ w: PageWord) {
        heard(kind, w)
        switch (kind, w) {
        case (.chat, .shows(let id)):
            shows = id
            if let d = document { document = nil; chat?.pdf(d) }
        case (.reply, .shows(let id)): replies = id; voice.page = reply; cloud?.follow(id)
        case (.reply, .tall(let t)): voice.pageTall = t
        case (.reply, .gone): dropReply()
        case (.reply, .picture(let d, let n)): if let i = NSImage(data: d), i.isValid { voice.enlarge(Large(image: i, title: n, data: d)) }
        case (.reply, .pdf(let p)): if let chat, !shows.isEmpty { openChat(); chat.pdf(p) } else { document = p; openChat() }
        case (.cloud, .shows(let id)): if !voice.mini, !replies.isEmpty, id != replies { cloud?.follow(replies) }
        case (.cloud, .gone): dropCloud()
        case (.chat, .reads(let on)), (.reply, .reads(let on)): reads(kind, on)
        case (.chat, .talk): talk()
        case (.chat, .quiet): voice.quiet()
        default: break
        }
    }
    private func sound() {
        guard let cloud else { sounded = false; return }
        let who = voice.speaking ? "agent" : voice.state == .hearing ? "user" : ""
        if !who.isEmpty || sounded { cloud.voice(who, voice.speaking ? voice.out : voice.level) }
        sounded = !who.isEmpty
    }
}

/// The page, and the way to talk to it.
@MainActor class Page: NSObject {
    let kind: PageKind, web: WKWebView, url: URL
    private let guide: Guide
    init(_ kind: PageKind, url: URL, said: @escaping (PageWord) -> Void) {
        self.kind = kind; self.url = url
        // nothing of the page is written to disk: the key stays in the Keychain, and the page's own settings start as new at every opening
        let c = WKWebViewConfiguration(); c.websiteDataStore = .nonPersistent()
        c.mediaTypesRequiringUserActionForPlayback = []         // a reply is read aloud long after the click that asked for it
        c.preferences.isElementFullscreenEnabled = false
        guide = Guide(home: url, said: said); guide.quiet = kind != .chat
        c.userContentController.add(guide, name: "ghost")
        // the checks of this app mark every request, also the page's, so that nothing of theirs counts as the owner's
        if ProcessInfo.processInfo.environment["GHOST_SCREEN_ORIGIN"] == "probe" { c.userContentController.addUserScript(WKUserScript(source: Page.probe, injectionTime: .atDocumentStart, forMainFrameOnly: true)) }
        web = WKWebView(frame: .zero, configuration: c)
        // on a locked Mac no window counts as visible, and WebKit draws none of them: in a check they are drawn anyway
        if ProcessInfo.processInfo.environment["GHOST_SCREEN_ORIGIN"] == "probe", web.responds(to: NSSelectorFromString("_setWindowOcclusionDetectionEnabled:")) { web.setValue(false, forKey: "windowOcclusionDetectionEnabled") }
        web.allowsBackForwardNavigationGestures = false; web.underPageBackgroundColor = NSColor(red: 0.05, green: 0.047, blue: 0.06, alpha: 1)
        web.navigationDelegate = guide; web.uiDelegate = guide
        super.init()
        web.load(URLRequest(url: url))
    }
    private static let probe = """
        { const F = window.fetch, S = WebSocket.prototype.send;
          window.fetch = (u, o = {}) => F(u, { ...o, headers: { ...o.headers, 'X-Ghost-Origin': 'probe' } });
          WebSocket.prototype.send = function (d) { try { const o = JSON.parse(d); if (o.key) { o.probe = true; d = JSON.stringify(o); } } catch {} return S.call(this, d); }; }
        """
    /// A closed window draws nothing and holds no line to the server.
    func end() {
        web.configuration.userContentController.removeAllScriptMessageHandlers()
        web.stopLoading(); web.navigationDelegate = nil; web.uiDelegate = nil
        web.loadHTMLString("", baseURL: nil); web.removeFromSuperview()
    }
    /// Clear: hides what it shows now. The conversation goes on.
    func wipe() { run("wipe?.()") }
    func pdf(_ path: String) { if let d = try? JSONSerialization.data(withJSONObject: [path]), let s = String(data: d, encoding: .utf8) { run("pdf?.(\(s)[0])") } }
    private func run(_ js: String) { web.evaluateJavaScript("window.__dash?." + js + "; 0", completionHandler: nil) }
    func follow(_ sid: String) { if PageWord.name(sid) { run("follow?.('\(sid)')") } }
    func hush() { run("hush?.()") }
    /// The request that runs in the conversation it shows, whoever asked.
    func stop() { run("stop?.()") }
    /// Who makes a sound now, for the face in the cloud: "agent", "user" or "".
    func voice(_ who: String, _ level: Double) { run("voice?.('\(who)',\(String(format: "%.3f", level.isFinite ? min(1, max(0, level)) : 0)))") }

    /// The window stays on the dashboard: other sites open in the browser, and a page that can't be reached says so.
    @MainActor final class Guide: NSObject, WKNavigationDelegate, WKUIDelegate, WKScriptMessageHandler, WKDownloadDelegate {
        let home: URL, said: (PageWord) -> Void
        var quiet = false                                   // who shows it has something else to show when it can't be opened
        init(home: URL, said: @escaping (PageWord) -> Void = { _ in }) { self.home = home; self.said = said }
        static func outside(_ u: URL?, home: URL) -> Bool {
            guard let u, let s = u.scheme?.lowercased(), s == "http" || s == "https" || s == "mailto" else { return false }
            return s == "mailto" || !same(u.host ?? "", u.port, s, home)
        }
        private static func same(_ host: String, _ port: Int?, _ scheme: String, _ home: URL) -> Bool {
            func p(_ n: Int?, _ s: String?) -> Int { n.flatMap { $0 > 0 ? $0 : nil } ?? (s == "https" ? 443 : 80) }
            return host == home.host && scheme == home.scheme?.lowercased() && p(port, scheme) == p(home.port, home.scheme)
        }
        /// What a link does in the window. Only the page itself may stand in it: anything else would put the conversation away.
        enum Way { case stay, browser, nowhere }
        static func way(_ u: URL?, home: URL) -> Way {
            guard let u else { return .nowhere }
            if outside(u, home: home) || ["tel", "sms", "facetime"].contains(u.scheme?.lowercased() ?? "") { return .browser }
            return u.absoluteString == "about:blank" || same(u.host ?? "", u.port, u.scheme?.lowercased() ?? "", home) && u.path == home.path ? .stay : .nowhere
        }
        func userContentController(_ c: WKUserContentController, didReceive m: WKScriptMessage) {
            guard m.frameInfo.isMainFrame, Guide.same(m.frameInfo.securityOrigin.host, m.frameInfo.securityOrigin.port, m.frameInfo.securityOrigin.protocol, home), let w = PageWord.parse(m.body) else { return }
            said(w)
        }
        func webView(_ w: WKWebView, decidePolicyFor a: WKNavigationAction, decisionHandler: @escaping @MainActor (WKNavigationActionPolicy) -> Void) {
            if a.shouldPerformDownload { decisionHandler(.download); return }
            guard a.targetFrame?.isMainFrame != false else { decisionHandler(.allow); return }
            let way = Guide.way(a.request.url, home: home)
            if way == .browser, let u = a.request.url { NSWorkspace.shared.open(u) }
            decisionHandler(way == .stay ? .allow : .cancel)
        }
        func webView(_ w: WKWebView, createWebViewWith c: WKWebViewConfiguration, for a: WKNavigationAction, windowFeatures: WKWindowFeatures) -> WKWebView? {
            if let u = a.request.url, Guide.way(u, home: home) == .browser { NSWorkspace.shared.open(u) }
            return nil
        }
        func webView(_ w: WKWebView, runOpenPanelWith p: WKOpenPanelParameters, initiatedByFrame f: WKFrameInfo, completionHandler: @escaping @MainActor ([URL]?) -> Void) {
            let o = NSOpenPanel(); o.allowsMultipleSelection = p.allowsMultipleSelection; o.canChooseDirectories = false
            o.begin { completionHandler($0 == .OK ? o.urls : nil) }
        }
        func webView(_ w: WKWebView, didFailProvisionalNavigation n: WKNavigation!, withError e: Error) { failed(w, e) }
        func webView(_ w: WKWebView, didFail n: WKNavigation!, withError e: Error) { failed(w, e) }
        /// Another page than before, or none: whatever the last one read aloud is over.
        func webView(_ w: WKWebView, didCommit n: WKNavigation!) { said(.reads(false)) }
        /// macOS ended the page (memory): it comes back. Not for ever, when it ends each time.
        private var ends: [Date] = []
        func webViewWebContentProcessDidTerminate(_ w: WKWebView) {
            said(.reads(false)); ends = ends.filter { $0.timeIntervalSinceNow > -60 } + [Date()]
            if ends.count <= 3 { w.load(URLRequest(url: home)) } else { failed(w, NSError(domain: "Ghost", code: 1, userInfo: [NSLocalizedDescriptionKey: "macOS ended the page several times in a minute."])) }
        }
        private func failed(_ w: WKWebView, _ e: Error) {
            // 102: the navigation became a download
            guard (e as NSError).code != NSURLErrorCancelled, !((e as NSError).domain == "WebKitErrorDomain" && (e as NSError).code == 102) else { return }
            if quiet { said(.gone); return }
            func esc(_ s: String) -> String { s.replacingOccurrences(of: "&", with: "&amp;").replacingOccurrences(of: "<", with: "&lt;") }
            let host = esc(home.host ?? "the dashboard")
            w.loadHTMLString("""
                <body style="background:#120f1c;color:#cfc8e6;font:15px -apple-system;display:flex;height:100vh;margin:0;align-items:center;justify-content:center;text-align:center">
                <div><p style="font-size:19px;color:#fff">The dashboard at \(host) can’t be opened.</p><p>\(esc(e.localizedDescription))</p>
                <p style="color:#8f86ad">Check the dashboard’s address in Settings, then close this window and open it again.</p></div></body>
                """, baseURL: nil)
        }

        // MARK: downloads go to the Downloads folder, under a name that is free
        private var saved: [ObjectIdentifier: URL] = [:]
        static var folder: URL?                             // of the checks
        func webView(_ w: WKWebView, navigationAction a: WKNavigationAction, didBecome d: WKDownload) { d.delegate = self }
        func webView(_ w: WKWebView, navigationResponse r: WKNavigationResponse, didBecome d: WKDownload) { d.delegate = self }
        static func free(_ name: String, in dir: URL, taken: (URL) -> Bool = { FileManager.default.fileExists(atPath: $0.path) }) -> URL {
            var n = name.replacingOccurrences(of: "/", with: "-").trimmingCharacters(in: .whitespacesAndNewlines)
            while n.hasPrefix(".") { n.removeFirst() }
            if n.isEmpty { n = "file" }
            let base = (n as NSString).deletingPathExtension, ext = (n as NSString).pathExtension
            var u = dir.appendingPathComponent(n), i = 2
            while taken(u) { u = dir.appendingPathComponent(base + " \(i)" + (ext.isEmpty ? "" : "." + ext)); i += 1 }
            return u
        }
        func download(_ d: WKDownload, decideDestinationUsing r: URLResponse, suggestedFilename n: String, completionHandler: @escaping @MainActor (URL?) -> Void) {
            guard let dir = Guide.folder ?? FileManager.default.urls(for: .downloadsDirectory, in: .userDomainMask).first else { completionHandler(nil); return }
            let u = Guide.free(n, in: dir); saved[ObjectIdentifier(d)] = u; completionHandler(u)
        }
        func downloadDidFinish(_ d: WKDownload) {
            guard let u = saved.removeValue(forKey: ObjectIdentifier(d)) else { return }
            DistributedNotificationCenter.default().post(name: Notification.Name("com.apple.DownloadFileFinished"), object: u.path)      // the Dock's Downloads stack jumps
        }
        func download(_ d: WKDownload, didFailWithError e: Error, resumeData: Data?) {
            saved[ObjectIdentifier(d)] = nil
            let a = NSAlert(); a.messageText = "The file could not be saved"; a.informativeText = e.localizedDescription
            if let w = d.webView?.window { a.beginSheetModal(for: w) }
        }
    }
}

/// The conversation's window, with the page in it.
@MainActor final class PageWindow: Page, NSWindowDelegate {
    let window: NSWindow
    private let closed: () -> Void
    init(_ kind: PageKind, url: URL, said: @escaping (PageWord) -> Void, closed: @escaping () -> Void) {
        self.closed = closed
        window = NSWindow(contentRect: NSRect(x: 0, y: 0, width: 760, height: 860), styleMask: [.titled, .closable, .miniaturizable, .resizable, .fullSizeContentView], backing: .buffered, defer: false)
        super.init(kind, url: url, said: said)
        window.title = "Ghost"; window.titlebarAppearsTransparent = true
        window.isReleasedWhenClosed = false; window.isRestorable = false; window.tabbingMode = .disallowed
        window.appearance = NSAppearance(named: .darkAqua); window.backgroundColor = web.underPageBackgroundColor
        window.minSize = NSSize(width: 480, height: 480)
        let box = NSView(); window.contentView = box
        web.translatesAutoresizingMaskIntoConstraints = false; box.addSubview(web)
        // the page's own buttons are at its top: they start below the window's
        NSLayoutConstraint.activate([web.leadingAnchor.constraint(equalTo: box.leadingAnchor), web.trailingAnchor.constraint(equalTo: box.trailingAnchor), web.bottomAnchor.constraint(equalTo: box.bottomAnchor),
                                     web.topAnchor.constraint(equalTo: box.topAnchor, constant: 28)])
        if !window.setFrameUsingName(kind.rawValue) { window.center() }
        window.setFrameAutosaveName(kind.rawValue)
        window.delegate = self
    }
    func windowWillClose(_ n: Notification) { window.delegate = nil; end(); closed() }
    func front() { window.makeKeyAndOrderFront(nil) }
}
