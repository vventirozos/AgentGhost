import SwiftUI
import WebKit

/// The look every surface of the app shares: dark, the ghost's violet, soft cards.
enum Ink {
    static let back = Color(red: 0.07, green: 0.06, blue: 0.11)
    static let card = Color.white.opacity(0.06)
    static let line = Color.white.opacity(0.10)
    static let dim = Color.white.opacity(0.55)
    static let deep = Color(red: 0.2, green: 0.13, blue: 0.45)
}

extension View {
    /// The dark sheet behind a floating surface.
    func surface(_ radius: CGFloat = 22) -> some View {
        let shape = RoundedRectangle(cornerRadius: radius, style: .continuous)
        return background(shape.fill(Ink.back.opacity(0.96))).overlay(shape.strokeBorder(Ink.line)).clipShape(shape).environment(\.colorScheme, .dark)
    }
    func card(_ radius: CGFloat = 14) -> some View {
        let shape = RoundedRectangle(cornerRadius: radius, style: .continuous)
        return background(shape.fill(Ink.card)).overlay(shape.strokeBorder(Ink.line))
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
    var color = Color.white
    var body: some View {
        HStack(spacing: 3) {
            ForEach(Array(levels.enumerated()), id: \.offset) { _, l in Capsule().fill(color.opacity(0.9)).frame(width: 3, height: 4 + 22 * min(1, max(0, l))) }
        }.frame(height: 26).accessibilityHidden(true)
    }
}

struct TileStyle: ButtonStyle {
    func makeBody(configuration c: Configuration) -> some View { c.label.opacity(c.isPressed ? 0.6 : 1).contentShape(RoundedRectangle(cornerRadius: 14)) }
}
/// One of the four large buttons of the menu-bar panel.
struct Tile: View {
    let icon: String, title: String, sub: String
    var on = false
    let action: () -> Void
    var body: some View {
        Button(action: action) {
            VStack(alignment: .leading, spacing: 6) {
                Image(systemName: icon).font(.system(size: 15, weight: .semibold)).foregroundStyle(on ? .white : Look.accent).frame(width: 30, height: 30)
                    .background(Circle().fill(on ? AnyShapeStyle(Look.accent) : AnyShapeStyle(Look.accent.opacity(0.18))))
                Text(title).font(.system(size: 12, weight: .semibold)).foregroundStyle(.white).lineLimit(1)
                Text(sub).font(.system(size: 10)).foregroundStyle(Ink.dim).lineLimit(1)
            }.frame(maxWidth: .infinity, alignment: .leading).padding(11).card()
        }.buttonStyle(TileStyle()).accessibilityLabel(title + ", " + sub)
    }
}

struct SwitchStyle: ToggleStyle {
    func makeBody(configuration c: Configuration) -> some View {
        Button { c.isOn.toggle() } label: {
            HStack { c.label; Spacer()
                Capsule().fill(c.isOn ? Look.accent : Color.white.opacity(0.18)).frame(width: 34, height: 20)
                    .overlay(alignment: c.isOn ? .trailing : .leading) { Circle().fill(.white).padding(2) }
            }.contentShape(Rectangle())
        }.buttonStyle(.plain).accessibilityAddTraits(c.isOn ? [.isToggle, .isSelected] : .isToggle)
    }
}
/// A line of the panel's list: a small picture, a name, and something at the right.
struct Line<T: View>: View {
    let icon: String, title: String
    @ViewBuilder var trailing: T
    var body: some View {
        HStack(spacing: 9) {
            Image(systemName: icon).font(.system(size: 12, weight: .semibold)).foregroundStyle(Ink.dim).frame(width: 18)
            Text(title).font(.system(size: 12)).foregroundStyle(.white)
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
        Menu {
            Button((uid.isEmpty ? "✓ " : "") + "What the Mac uses") { uid = "" }
            Divider()
            ForEach(list) { d in Button((d.uid == uid ? "✓ " : "") + d.name) { uid = d.uid } }
        } label: {
            Text(Devices.name(input: input, uid: uid, among: devices)).font(.system(size: 11)).lineLimit(1).truncationMode(.tail)
        }
        .menuStyle(.button).buttonStyle(.plain).menuIndicator(.visible).foregroundStyle(.white.opacity(0.85))
        .padding(.horizontal, 9).frame(height: 22).frame(maxWidth: 170, alignment: .trailing).fixedSize(horizontal: true, vertical: false)
        .background(Capsule().fill(Ink.card)).overlay(Capsule().strokeBorder(Ink.line))
        .accessibilityLabel(input ? "Microphone" : "Speaker")
    }
}

/// What the menu-bar panel shows besides the voice: set by the app each time it opens.
@MainActor
final class Shell: ObservableObject {
    @Published var paused = Settings.paused
    @Published var askKey = ""
    @Published var talkKey = ""
    @Published var front: (app: String, bundle: String, hidden: Bool)?
    @Published var inScreenshots = false
    @Published var allowed = true
    @Published var link = ""                           // "Connected to your agent", or what is wrong
    @Published var linked = false
    var ask: () -> Void = {}, area: () -> Void = {}, dashboard: () -> Void = {}, pause: () -> Void = {}, settings: () -> Void = {}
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
        case .off: return (voice.speaking ? "Reading the reply" : voice.working ? "Working on it" : "Ready", voice.working || voice.speaking ? Look.accent : Ink.dim)
        }
    }
    var body: some View {
        let talking = voice.state == .listening || voice.state == .hearing
        VStack(alignment: .leading, spacing: 12) {
            HStack(spacing: 10) {
                Orb(size: 34)
                VStack(alignment: .leading, spacing: 2) {
                    Text("Ghost AI").font(.system(size: 14, weight: .semibold)).foregroundStyle(.white)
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
                    Button((shell.inScreenshots ? "✓ " : "") + "Show the Question Box in Screenshots") { shell.screenshots() }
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
                Tile(icon: "square.grid.2x2", title: "Dashboard", sub: "Opens in its own window") { shell.close(); shell.dashboard() }
                Tile(icon: shell.paused ? "eye" : "eye.slash", title: shell.paused ? "Resume looking" : "Pause looking", sub: shell.paused ? "No pictures are kept now" : "Keeps no pictures", on: shell.paused) { shell.pause() }
            }
            VStack(spacing: 0) {
                Toggle(isOn: $voice.wake) { Line(icon: "waveform", title: "Listen for “Hey Ghost”") { EmptyView() } }.toggleStyle(SwitchStyle())
                Divider().overlay(Ink.line)
                Toggle(isOn: $voice.speak) { Line(icon: "speaker.wave.2", title: "Read replies aloud") { EmptyView() } }.toggleStyle(SwitchStyle())
                Divider().overlay(Ink.line)
                Line(icon: "mic", title: "Microphone") { DevicePick(input: true, uid: $voice.micUID, devices: voice.devices) }
                HStack(spacing: 2) { ForEach(0..<40, id: \.self) { i in Capsule().fill(Double(i) / 40 < voice.level ? Color.green : Color.white.opacity(0.12)).frame(height: 3) } }
                    .padding(.leading, 27).padding(.bottom, 6).accessibilityHidden(true)
                Divider().overlay(Ink.line)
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

/// The slim bar at the top of the screen while someone talks, Ghost works on it, or reads the reply.
struct VoiceBarView: View {
    @ObservedObject var voice: Voice
    private var show: (label: String, text: String, color: Color) {
        if !voice.note.isEmpty { return ("Ghost AI", voice.note, .orange) }
        if voice.state == .hearing { return (voice.dictate != nil ? "Hearing your question" : "Hearing you", "…", .red) }
        if voice.speaking { return ("Ghost", voice.reply.isEmpty ? "…" : voice.reply, Look.accent) }
        if voice.working { return (voice.step.isEmpty ? "Working on it" : voice.step, voice.said, Look.accent) }
        return ("Listening", voice.dictate != nil ? "Say your question" : voice.left != nil ? "Go on, no need for “Hey Ghost”" : "Say what you want", .red)
    }
    var body: some View {
        let s = show, mic = voice.state == .listening || voice.state == .hearing
        HStack(spacing: 14) {
            Orb(size: 44, ring: .red, progress: mic && !voice.speaking ? voice.left : nil)
            VStack(alignment: .leading, spacing: 3) {
                Text(s.label).font(.system(size: 10, weight: .semibold)).foregroundStyle(s.color).lineLimit(1)
                if voice.note.isEmpty {
                    Text(s.text).font(.system(size: 14)).foregroundStyle(.white).lineLimit(1).truncationMode(voice.speaking ? .tail : .head)
                } else {                                              // a note is read whole: two lines, and smaller
                    Text(s.text).font(.system(size: 12)).foregroundStyle(.white).lineLimit(2).minimumScaleFactor(0.8).fixedSize(horizontal: false, vertical: true)
                    if voice.note.contains("System Settings") {
                        Button("Open the Microphone settings") { NSWorkspace.shared.open(URL(string: "x-apple.systempreferences:com.apple.preference.security?Privacy_Microphone")!) }
                            .buttonStyle(.plain).font(.system(size: 11, weight: .semibold)).foregroundStyle(Look.accent)
                    }
                }
            }
            Spacer(minLength: 8)
            Wave(levels: voice.trail, color: voice.speaking ? Look.accent : .white)
            Button { voice.stopNow() } label: { Image(systemName: voice.speaking || voice.working && !mic ? "stop.fill" : "xmark").font(.system(size: 11, weight: .semibold)).foregroundStyle(.white).frame(width: 28, height: 28).background(Circle().fill(Color.white.opacity(0.12))) }
                .buttonStyle(.plain).help(voice.speaking ? "Stop reading" : mic ? "Stop listening" : "Stop the request").accessibilityLabel("Stop")
        }
        .padding(.horizontal, 14).frame(width: 560).frame(minHeight: 68).padding(.vertical, voice.note.isEmpty ? 0 : 8).surface(34)
        .accessibilityElement(children: .contain).accessibilityLabel("Ghost AI voice")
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
