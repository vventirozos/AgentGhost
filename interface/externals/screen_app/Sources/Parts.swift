import SwiftUI
import WebKit

/// The look every surface of the app shares: the system's own. Its material, its text colours, its accent colour and
/// its light or dark; the ghost's violet stays in the ghost.
enum Ink {
    static let card = Color.primary.opacity(0.06)
    static let line = Color.primary.opacity(0.10)
    static let dim = Color.secondary
    static let deep = Color(red: 0.2, green: 0.13, blue: 0.45)
}

extension View {
    /// The sheet behind a floating surface: glass where the system has it. The tint over it keeps text readable over
    /// whatever lies under the window.
    func surface(_ radius: CGFloat = 22) -> some View {
        let shape = RoundedRectangle(cornerRadius: radius, style: .continuous)
        return background {
            ZStack {
                if #available(macOS 26.0, *) { Color.clear.glassEffect(.regular, in: shape) } else { shape.fill(.regularMaterial) }
                shape.fill(Color(nsColor: .windowBackgroundColor).opacity(0.72))
                shape.strokeBorder(Color.primary.opacity(0.12))
            }
        }.clipShape(shape)
    }
    func card(_ radius: CGFloat = 12) -> some View {
        background(RoundedRectangle(cornerRadius: radius, style: .continuous).fill(Ink.card))
    }
}

/// Ghost works on a request: light moves around the edge, slowly changing colour.
struct Glow: View {
    let radius: CGFloat
    static let colors: [Color] = [Color(red: 0.55, green: 0.4, blue: 1), Color(red: 0.25, green: 0.6, blue: 1), Color(red: 0.3, green: 0.9, blue: 0.9),
                                  Color(red: 1, green: 0.45, blue: 0.75), Color(red: 1, green: 0.65, blue: 0.3), Color(red: 0.55, green: 0.4, blue: 1)]
    var body: some View {
        TimelineView(.animation) { t in
            let a = t.date.timeIntervalSinceReferenceDate.truncatingRemainder(dividingBy: 3600)      // small: an angle of billions loses its colours
            let shape = RoundedRectangle(cornerRadius: radius, style: .continuous)
            let g = AngularGradient(colors: Glow.colors, center: .center, angle: .degrees(a * 110))
            ZStack {
                shape.stroke(g, lineWidth: 7).blur(radius: 10).opacity(0.7 + 0.3 * sin(a * 2.2))
                shape.strokeBorder(g, lineWidth: 2)
            }
        }.allowsHitTesting(false).accessibilityHidden(true)
    }
}
/// The same light as a wave, where the sound's bars are while somebody talks.
struct Thinking: View {
    var body: some View {
        TimelineView(.animation) { t in
            let a = t.date.timeIntervalSinceReferenceDate.truncatingRemainder(dividingBy: 3600)      // small: an angle of billions loses its colours
            HStack(spacing: 3) {
                ForEach(0..<22, id: \.self) { i in
                    let x = Double(i), h = 0.5 + 0.5 * sin(a * 4.2 - x * 0.55) * cos(a * 1.3 + x * 0.21)
                    Capsule().fill(Glow.colors[i % 5].opacity(0.95)).frame(width: 3, height: 5 + 20 * max(0, h))
                }
            }.frame(height: 26)
        }.accessibilityHidden(true)
    }
}

/// The ghost in its circle. `progress`: a ring around it, 1 to 0 (the time left to answer).
struct Orb: View {
    var size: CGFloat = 40
    var ring = Look.accent
    var progress: Double? = nil
    var body: some View {
        let g = size * 0.56
        ZStack {
            Circle().fill(RadialGradient(colors: [Look.accent.opacity(0.95), Ink.deep], center: .topLeading, startRadius: 2, endRadius: size))
            Ghost().fill(.white).frame(width: g, height: g)
            Ghost.face(CGRect(x: 0, y: 0, width: g, height: g), small: false).fill(Ink.deep).frame(width: g, height: g)
            if let p = progress {
                Circle().trim(from: 0, to: max(0.001, min(1, p))).stroke(ring, style: StrokeStyle(lineWidth: 3, lineCap: .round)).rotationEffect(.degrees(-90)).padding(-5)
            }
        }.frame(width: size, height: size).accessibilityHidden(true)
    }
}

/// The last levels as bars, the newest at the right.
struct Wave: View {
    let levels: [Double]
    var color = Color.primary
    var body: some View {
        HStack(spacing: 3) {
            ForEach(Array(levels.enumerated()), id: \.offset) { _, l in Capsule().fill(color.opacity(0.9)).frame(width: 3, height: 4 + 22 * min(1, max(0, l))) }
        }.frame(height: 26).accessibilityHidden(true)
    }
}

struct TileStyle: ButtonStyle {
    func makeBody(configuration c: Configuration) -> some View { c.label.opacity(c.isPressed ? 0.6 : 1).contentShape(RoundedRectangle(cornerRadius: 14)) }
}
/// One of the large buttons of the menu-bar panel.
struct Tile: View {
    let icon: String, title: String, sub: String
    var on = false
    let action: () -> Void
    var body: some View {
        Button(action: action) {
            VStack(alignment: .leading, spacing: 6) {
                Image(systemName: icon).font(.system(size: 14, weight: .semibold)).foregroundStyle(on ? Color.white : Color.accentColor).frame(width: 30, height: 30)
                    .background(Circle().fill(on ? AnyShapeStyle(Color.accentColor) : AnyShapeStyle(Color.primary.opacity(0.08))))
                Text(title).font(.system(size: 12, weight: .semibold)).foregroundStyle(.primary).lineLimit(1)
                Text(sub).font(.system(size: 10)).foregroundStyle(Ink.dim).lineLimit(1)
            }.frame(maxWidth: .infinity, alignment: .leading).padding(11).card()
        }.buttonStyle(TileStyle()).accessibilityLabel(title + ", " + sub)
    }
}

/// A line of the panel's list: a small picture, a name, and something at the right.
struct Line<T: View>: View {
    let icon: String, title: String
    @ViewBuilder var trailing: T
    var body: some View {
        HStack(spacing: 9) {
            Image(systemName: icon).font(.system(size: 12, weight: .semibold)).foregroundStyle(Ink.dim).frame(width: 18)
            Text(title).font(.system(size: 12)).foregroundStyle(.primary)
            Spacer(minLength: 6); trailing
        }.frame(height: 30)
    }
}
/// A choice of device: the one in use, and a menu of the others.
struct DevicePick: View {
    let input: Bool
    @Binding var uid: String
    let devices: [AudioDevice]
    var body: some View {
        let list = devices.filter { (input ? $0.inputs : $0.outputs) > 0 }
        Picker(input ? "Microphone" : "Speaker", selection: $uid) {
            Text("What the Mac uses").tag("")
            Divider()
            ForEach(list) { d in Text(d.name).tag(d.uid) }
            if !uid.isEmpty, !list.contains(where: { $0.uid == uid }) { Text(Devices.name(input: input, uid: uid, among: devices)).tag(uid) }     // unplugged
        }
        .labelsHidden().pickerStyle(.menu).controlSize(.small).frame(maxWidth: 176, alignment: .trailing).fixedSize()
    }
}

/// What the menu-bar panel shows besides the voice: set by the app each time it opens.
@MainActor
final class Shell: ObservableObject {
    @Published var askKey = ""
    @Published var talkKey = ""
    @Published var front: (app: String, bundle: String, hidden: Bool)?
    @Published var inScreenshots = false
    @Published var allowed = true
    @Published var link = ""                           // "Connected to your agent", or what is wrong
    @Published var linked = false
    var ask: () -> Void = {}, reply: () -> Void = {}, files: () -> Void = {}, area: () -> Void = {}, dashboard: () -> Void = {}, settings: () -> Void = {}
    var quit: () -> Void = {}, hide: (String, Bool) -> Void = { _, _ in }, screenshots: () -> Void = {}, permission: () -> Void = {}, close: () -> Void = {}

    func check() {
        guard let base = Settings.interfaceURL, !Settings.key.isEmpty else { linked = false; link = "Not set up yet: open Settings"; return }
        link = "Looking for your agent…"
        Task {
            let ok = await VoiceWire.reachable(base: base, key: Settings.key)
            linked = ok; link = ok ? "Connected to your agent" : "Can't reach your agent"
        }
    }
}

/// The panel under the menu-bar ghost: everything in one place.
struct PopoverView: View {
    @ObservedObject var voice: Voice
    @ObservedObject var shell: Shell
    private var status: (String, Color) {
        if !voice.note.isEmpty { return (voice.note, .orange) }
        switch voice.state {
        case .hearing: return ("Hearing you", .red)
        case .listening: return ("Listening", .red)
        case .waiting: return (voice.speaking ? "Reading the reply" : voice.working ? "Working on it" : "Waiting for “Hey Ghost”", .green)
        case .off: return (voice.speaking ? "Reading the reply" : voice.working ? "Working on it" : "Ready", voice.working || voice.speaking ? Color.accentColor : Ink.dim)
        }
    }
    var body: some View {
        let talking = voice.state == .listening || voice.state == .hearing
        VStack(alignment: .leading, spacing: 12) {
            HStack(spacing: 10) {
                Orb(size: 34)
                VStack(alignment: .leading, spacing: 2) {
                    Text("Ghost AI").font(.system(size: 14, weight: .semibold)).foregroundStyle(.primary)
                    HStack(spacing: 5) { Circle().fill(status.1).frame(width: 6, height: 6); Text(status.0).font(.system(size: 11)).foregroundStyle(Ink.dim).lineLimit(2) }
                }
                Spacer()
                Menu {
                    if let f = shell.front {
                        if f.bundle.isEmpty { Text("\(f.app) can't be hidden by name: use a title word in Settings") }
                        else { Button(f.hidden ? "Capture \(f.app) Again" : "Never Capture \(f.app)") { shell.hide(f.bundle, !f.hidden) } }
                        Divider()
                    }
                    Button("Ask About an Area…") { shell.close(); shell.area() }
                    Button((shell.inScreenshots ? "✓ " : "") + "Show Ghost AI in Screenshots") { shell.screenshots() }
                    if !shell.allowed { Button("Allow Screen Recording…") { shell.permission() } }
                    Divider()
                    Button("New Voice Conversation") { voice.newConversation() }
                    Button("Settings…") { shell.close(); shell.settings() }
                    Button("Quit Ghost AI") { shell.quit() }
                } label: { Image(systemName: "ellipsis").font(.system(size: 13, weight: .semibold)).frame(width: 28, height: 28).contentShape(Rectangle()) }
                    .menuStyle(.button).buttonStyle(.plain).menuIndicator(.hidden).foregroundStyle(Ink.dim).fixedSize().accessibilityLabel("More")
            }
            HStack(spacing: 8) {
                Tile(icon: talking ? "stop.fill" : "mic.fill", title: talking ? "Stop listening" : "Talk", sub: shell.talkKey.isEmpty ? "Say it out loud" : shell.talkKey, on: talking) { voice.talk() }
                Tile(icon: "viewfinder", title: "Ask about screen", sub: shell.askKey.isEmpty ? "Opens the question box" : shell.askKey) { shell.close(); shell.ask() }
            }
            HStack(spacing: 8) {
                Tile(icon: "doc.badge.plus", title: "Ask about a file", sub: "Or drop it on the ghost") { shell.close(); shell.files() }
                Tile(icon: "square.grid.2x2", title: "Dashboard", sub: "Opens in its own window") { shell.close(); shell.dashboard() }
            }
            Tile(icon: "text.bubble", title: "Reply window", sub: "Read the last reply, or type a message") { shell.close(); shell.reply() }
            VStack(spacing: 0) {
                Line(icon: "waveform", title: "Listen for “Hey Ghost”") { Toggle("Listen for “Hey Ghost”", isOn: $voice.wake).labelsHidden().toggleStyle(.switch).controlSize(.small) }
                Divider()
                Line(icon: "speaker.wave.2", title: "Read replies aloud") { Toggle("Read replies aloud", isOn: $voice.speak).labelsHidden().toggleStyle(.switch).controlSize(.small) }
                Divider()
                Line(icon: "mic", title: "Microphone") { DevicePick(input: true, uid: $voice.micUID, devices: voice.devices) }
                HStack(spacing: 2) { ForEach(0..<40, id: \.self) { i in Capsule().fill(Double(i) / 40 < voice.level ? Color.green : Color.primary.opacity(0.12)).frame(height: 3) } }
                    .padding(.leading, 27).padding(.bottom, 6).accessibilityHidden(true)
                Divider()
                Line(icon: "headphones", title: "Speaker") { DevicePick(input: false, uid: $voice.speakerUID, devices: voice.devices) }
            }.padding(.horizontal, 11).padding(.vertical, 3).card()
            HStack(spacing: 6) {
                Circle().fill(shell.linked ? Color.green : Color.orange).frame(width: 6, height: 6)
                Text(shell.link).font(.system(size: 10)).foregroundStyle(Ink.dim)
                Spacer()
            }
        }.padding(14).frame(width: 320).surface()
    }
}

/// The slim bar at the top of the screen while someone talks, Ghost works on it, or reads the reply. A click opens it
/// to the whole reply in writing.
struct VoiceBarView: View {
    @ObservedObject var voice: Voice
    @FocusState private var typing: Bool
    private var show: (label: String, text: String, color: Color) {
        if !voice.note.isEmpty { return ("Ghost AI", voice.note, .orange) }
        if voice.state == .hearing { return (voice.dictate != nil ? "Hearing your question" : "Hearing you", "…", .red) }
        if voice.speaking { return ("Ghost", voice.reply.isEmpty ? "…" : voice.reply, Look.accent) }
        if voice.working { return (voice.step.isEmpty ? "Working on it" : voice.step, voice.said, Look.accent) }
        if voice.idle, voice.said.isEmpty, voice.answer.isEmpty { return ("Ghost", "What can I do for you?", Look.accent) }
        if voice.idle, !voice.aside { return ("Ghost", voice.answer.isEmpty ? voice.said : VoiceBarView.line(voice.answer), Look.accent) }
        return ("Listening", voice.dictate != nil ? "Say your question" : voice.left != nil ? "Waiting for you to speak" : "Say what you want", .red)
    }
    private var thinking: Bool { voice.working && !voice.speaking && voice.state != .listening && voice.state != .hearing }
    private var canOpen: Bool { !voice.aside && (!voice.said.isEmpty || !voice.answer.isEmpty) }
    var body: some View {
        let s = show, mic = voice.state == .listening || voice.state == .hearing, radius: CGFloat = voice.open ? 24 : 34
        VStack(spacing: 0) {
            HStack(spacing: 14) {
                Orb(size: 44, ring: .red, progress: mic && !voice.speaking ? voice.left : nil)
                VStack(alignment: .leading, spacing: 3) {
                    Text(s.label).font(.system(size: 10, weight: .semibold)).foregroundStyle(s.color).lineLimit(1)
                    if voice.note.isEmpty {
                        Text(s.text).font(.system(size: 14)).foregroundStyle(.primary).lineLimit(1).truncationMode(voice.speaking || voice.idle ? .tail : .head)
                    } else {                                              // a note is read whole: two lines, and smaller
                        Text(s.text).font(.system(size: 12)).foregroundStyle(.primary).lineLimit(2).minimumScaleFactor(0.8).fixedSize(horizontal: false, vertical: true)
                        if voice.note.contains("System Settings") {
                            let screen = voice.note.contains("Screen & System Audio")
                            Button(screen ? "Open the Screen Recording settings" : "Open the Microphone settings") { NSWorkspace.shared.open(URL(string: "x-apple.systempreferences:com.apple.preference.security?Privacy_" + (screen ? "ScreenCapture" : "Microphone"))!) }
                                .buttonStyle(.link).font(.system(size: 11, weight: .semibold))
                        }
                    }
                }
                Spacer(minLength: 8)
                if thinking { Thinking() } else if !voice.idle { Wave(levels: voice.trail, color: voice.speaking ? Look.accent : .primary) }
                if canOpen { Image(systemName: "chevron.down").font(.system(size: 10, weight: .bold)).foregroundStyle(.secondary).rotationEffect(.degrees(voice.open ? 180 : 0)).accessibilityHidden(true) }
                if voice.escOn { Text("esc").font(.system(size: 10, weight: .medium, design: .rounded)).foregroundStyle(.secondary).padding(.horizontal, 5).padding(.vertical, 2)
                    .background(RoundedRectangle(cornerRadius: 5, style: .continuous).strokeBorder(Color.primary.opacity(0.25))).help("Esc stops this, from any app").accessibilityLabel("Escape stops this") }
                Button { voice.stopNow() } label: { Image(systemName: voice.idle ? "xmark" : voice.speaking || voice.working && !mic ? "stop.fill" : "xmark").font(.system(size: 11, weight: .semibold)).foregroundStyle(.primary).frame(width: 28, height: 28).background(Circle().fill(Color.primary.opacity(0.1))) }
                    .buttonStyle(.plain).help(voice.idle ? "Close" : voice.speaking ? "Stop reading" : mic ? "Stop listening (Esc)" : "Stop the request (Esc)").accessibilityLabel(voice.idle ? "Close" : "Stop")
            }
            .padding(.horizontal, 14).frame(minHeight: 68).padding(.vertical, voice.note.isEmpty ? 0 : 8)
            .contentShape(Rectangle()).onTapGesture { if canOpen { voice.open.toggle() } }
            .help(canOpen ? (voice.open ? "Click to close the written reply" : "Click to read the whole reply") : "")
            .accessibilityAddTraits(canOpen ? .isButton : [])
            if voice.open {
                Divider()
                ScrollViewReader { scroll in
                    ScrollView {
                        VStack(alignment: .leading, spacing: 12) {
                            ForEach(voice.past) { t in
                                Text(t.said).font(.system(size: 13)).foregroundStyle(.white).textSelection(.enabled).fixedSize(horizontal: false, vertical: true)
                                    .padding(.horizontal, 13).padding(.vertical, 8)
                                    .background(RoundedRectangle(cornerRadius: 16, style: .continuous).fill(Look.accent.opacity(0.75)))
                                    .frame(maxWidth: .infinity, alignment: .trailing).padding(.leading, 60)
                                Reply(text: t.answer).font(.system(size: 13)).textSelection(.enabled).frame(maxWidth: .infinity, alignment: .leading)
                            }
                            if !voice.said.isEmpty {
                                Text(voice.said).font(.system(size: 13)).foregroundStyle(.white).textSelection(.enabled).fixedSize(horizontal: false, vertical: true)
                                    .padding(.horizontal, 13).padding(.vertical, 8)
                                    .background(RoundedRectangle(cornerRadius: 16, style: .continuous).fill(Look.accent))
                                    .frame(maxWidth: .infinity, alignment: .trailing).padding(.leading, 60)
                            }
                            if voice.answer.isEmpty { if voice.working || !voice.said.isEmpty { Text(voice.working ? (voice.step.isEmpty ? "Working on it…" : voice.step + "…") : "No reply yet.").font(.system(size: 13)).foregroundStyle(.secondary) } }
                            else { Reply(text: voice.answer).font(.system(size: 13)).textSelection(.enabled).frame(maxWidth: .infinity, alignment: .leading) }
                            Color.clear.frame(height: 1).id("end")
                        }.padding(16)
                    }
                    .frame(maxHeight: 380)
                    .onScrollGeometryChange(for: CGPoint.self) { g in
                        CGPoint(x: g.contentOffset.y, y: g.contentSize.height - g.contentOffset.y - g.containerSize.height)
                    } action: { old, new in if new.y < 40 { voice.following = true } else if new.x < old.x - 1 { voice.following = false } }
                    .onChange(of: voice.answer) { if voice.following { scroll.scrollTo("end", anchor: .bottom) } }
                    .onChange(of: voice.said) { voice.following = true; scroll.scrollTo("end", anchor: .bottom) }
                    .onAppear { voice.following = true; scroll.scrollTo("end", anchor: .bottom) }
                }
                Divider()
                HStack(alignment: .bottom, spacing: 8) {
                    Button { voice.withScreen.toggle() } label: { Image(systemName: voice.withScreen ? "eye.fill" : "eye.slash") }.buttonStyle(RoundButton(filled: voice.withScreen))
                        .help(voice.withScreen ? "Goes with a picture of your screen, and is not remembered. Click for an ordinary message" : "An ordinary message. Click to send a picture of your screen with it")
                        .accessibilityLabel(voice.withScreen ? "With a picture of the screen" : "Without a picture of the screen")
                    TextField(voice.withScreen ? "Ask about your screen" : "Type a message", text: $voice.draft, axis: .vertical)
                        .textFieldStyle(.plain).font(.system(size: 14)).lineLimit(1...5).focused($typing).padding(.vertical, 5).accessibilityLabel("Message")
                        .onKeyPress(keys: [.return], phases: .down) { k in
                            guard k.modifiers.contains(.shift) else { return .ignored }
                            NSApp.sendAction(#selector(NSResponder.insertNewlineIgnoringFieldEditor(_:)), to: nil, from: nil)
                            return .handled
                        }
                        .onSubmit { voice.type() }
                    let empty = voice.draft.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty
                    Button { voice.type() } label: { Image(systemName: "arrow.up") }.buttonStyle(RoundButton(filled: !empty)).disabled(empty).help("Send (Return)").accessibilityLabel("Send")
                }
                .padding(.horizontal, 14).padding(.vertical, 8).contentShape(Rectangle())
                .onGeometryChange(for: CGRect.self) { $0.frame(in: .global) } action: { voice.fieldAt = $0 }
                .onDisappear { voice.fieldAt = .zero }
                .onChange(of: voice.askFocus) { typing = true }
                .onAppear { if voice.wantsKeys { typing = true } }
                .onChange(of: typing) { if typing { voice.wantsKeys = false } }
                if !voice.answer.isEmpty || !voice.said.isEmpty {
                    Divider()
                    HStack(spacing: 14) {
                        if !voice.answer.isEmpty { CopyButton(text: voice.answer, label: "Copy reply") }
                        Button { voice.clearScreen() } label: { Label("Clear", systemImage: "eraser").font(.system(size: 11)) }
                            .buttonStyle(.plain).foregroundStyle(.secondary).disabled(voice.working).opacity(voice.working ? 0.4 : 1)
                            .help(voice.working ? "Not while Ghost works on a request" : "Clears this window. Ghost still remembers the conversation").accessibilityLabel("Clear the window")
                        Spacer(); Text(voice.seeing ? "About your screen: not kept in the conversation" : voice.answer.isEmpty ? "" : "Kept in this conversation on the dashboard").font(.system(size: 10)).foregroundStyle(.secondary)
                    }.padding(.horizontal, 16).padding(.vertical, 8)
                }
            }
        }
        .frame(width: 560).surface(radius)
        .overlay { if thinking { Glow(radius: radius) } }
        .padding(VoiceBarView.margin)                         // room for the light around the edge
        .accessibilityElement(children: .contain).accessibilityLabel("Ghost AI voice")
    }
    static let margin: CGFloat = 16
    /// A reply as one line: without the marks of its formatting.
    static func line(_ t: String) -> String {
        t.replacingOccurrences(of: #"```[^\n]*|[*_`#>|]+|^\s*[-•]\s+"#, with: "", options: .regularExpression)
            .replacingOccurrences(of: #"\s*\n+\s*(?:[-•]\s+)?"#, with: " · ", options: .regularExpression).trimmingCharacters(in: .whitespaces)
    }
}

/// The dashboard as a window of its own: the page the browser would show, with the key filled in.
struct DashboardView: NSViewRepresentable {
    let url: URL
    func makeCoordinator() -> Guide { Guide(home: url) }
    func makeNSView(context: Context) -> WKWebView {
        // nothing of the page is written to disk: the key stays in the Keychain, and the page's own settings (its
        // "Hey Ghost" among them, which would answer beside the app's) start as new at every opening
        let c = WKWebViewConfiguration(); c.websiteDataStore = .nonPersistent()
        let w = WKWebView(frame: .zero, configuration: c)
        w.allowsBackForwardNavigationGestures = false
        w.navigationDelegate = context.coordinator; w.uiDelegate = context.coordinator
        w.load(URLRequest(url: url))
        return w
    }
    func updateNSView(_ v: WKWebView, context: Context) {}

    /// The window stays on the dashboard: other sites open in the browser, and a page that can't be reached says so.
    final class Guide: NSObject, WKNavigationDelegate, WKUIDelegate {
        let home: URL
        init(home: URL) { self.home = home }
        static func outside(_ u: URL?, home: URL) -> Bool {
            guard let u, let s = u.scheme?.lowercased(), s == "http" || s == "https" || s == "mailto" else { return false }
            return s == "mailto" || u.host != home.host || (u.port ?? -1) != (home.port ?? -1)
        }
        func webView(_ w: WKWebView, decidePolicyFor a: WKNavigationAction, decisionHandler: @escaping @MainActor (WKNavigationActionPolicy) -> Void) {
            if a.targetFrame?.isMainFrame != false, Guide.outside(a.request.url, home: home), let u = a.request.url { NSWorkspace.shared.open(u); decisionHandler(.cancel) } else { decisionHandler(.allow) }
        }
        func webView(_ w: WKWebView, createWebViewWith c: WKWebViewConfiguration, for a: WKNavigationAction, windowFeatures: WKWindowFeatures) -> WKWebView? {
            if let u = a.request.url { if Guide.outside(u, home: home) { NSWorkspace.shared.open(u) } else { w.load(a.request) } }
            return nil
        }
        func webView(_ w: WKWebView, runOpenPanelWith p: WKOpenPanelParameters, initiatedByFrame f: WKFrameInfo, completionHandler: @escaping @MainActor ([URL]?) -> Void) {
            let o = NSOpenPanel(); o.allowsMultipleSelection = p.allowsMultipleSelection; o.canChooseDirectories = false
            o.begin { completionHandler($0 == .OK ? o.urls : nil) }
        }
        func webView(_ w: WKWebView, didFailProvisionalNavigation n: WKNavigation!, withError e: Error) { failed(w, e) }
        func webView(_ w: WKWebView, didFail n: WKNavigation!, withError e: Error) { failed(w, e) }
        private func failed(_ w: WKWebView, _ e: Error) {
            guard (e as NSError).code != NSURLErrorCancelled else { return }
            func esc(_ s: String) -> String { s.replacingOccurrences(of: "&", with: "&amp;").replacingOccurrences(of: "<", with: "&lt;") }
            let host = esc(home.host ?? "the dashboard")
            w.loadHTMLString("""
                <body style="background:#120f1c;color:#cfc8e6;font:15px -apple-system;display:flex;height:100vh;margin:0;align-items:center;justify-content:center;text-align:center">
                <div><p style="font-size:19px;color:#fff">The dashboard at \(host) can’t be opened.</p><p>\(esc(e.localizedDescription))</p>
                <p style="color:#8f86ad">Check the dashboard’s address in Settings, then close this window and open it again.</p></div></body>
                """, baseURL: nil)
        }
    }
}
