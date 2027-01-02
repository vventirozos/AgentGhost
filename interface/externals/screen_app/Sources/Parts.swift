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

/// The microphone's level as a row of marks.
struct MicMeter: View {
    @ObservedObject var sound: Sound
    var body: some View {
        HStack(spacing: 2) { ForEach(0..<40, id: \.self) { i in Capsule().fill(Double(i) / 40 < sound.level ? Color.green : Color.primary.opacity(0.12)).frame(height: 3) } }
    }
}

/// The last levels as bars, the newest at the right.
struct Wave: View {
    @ObservedObject var sound: Sound
    var color = Color.primary
    var body: some View {
        HStack(spacing: 3) {
            ForEach(Array(sound.trail.enumerated()), id: \.offset) { _, l in Capsule().fill(color.opacity(0.9)).frame(width: 3, height: 4 + 22 * min(1, max(0, l))) }
        }.frame(height: 26).accessibilityHidden(true)
    }
}

struct TileStyle: ButtonStyle {
    func makeBody(configuration c: Configuration) -> some View { c.label.opacity(c.isPressed ? 0.6 : 1).contentShape(RoundedRectangle(cornerRadius: 14)) }
}
/// One of the large buttons of the menu-bar panel.
struct Tile: View {
    let icon: String, title: String, sub: String
    var on = false, news = false                     // news: an answer waits behind it
    let action: () -> Void
    var body: some View {
        Button(action: action) {
            VStack(alignment: .leading, spacing: 6) {
                Image(systemName: icon).font(.system(size: 14, weight: .semibold)).foregroundStyle(on ? Color.white : Color.accentColor).frame(width: 30, height: 30)
                    .background(Circle().fill(on ? AnyShapeStyle(Color.accentColor) : AnyShapeStyle(Color.primary.opacity(0.08))))
                    .overlay(alignment: .topTrailing) { if news { Circle().fill(.red).frame(width: 9, height: 9) } }
                Text(title).font(.system(size: 12, weight: .semibold)).foregroundStyle(.primary).lineLimit(1)
                Text(news ? "A new answer" : sub).font(.system(size: 10)).foregroundStyle(news ? Color.red : Ink.dim).lineLimit(1)
            }.frame(maxWidth: .infinity, alignment: .leading).padding(11).card()
        }.buttonStyle(TileStyle()).accessibilityLabel(title + ", " + (news ? "a new answer" : sub))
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
    @Published var replyKey = ""
    @Published var unread: Set<App.Box> = []
    @Published var front: (app: String, bundle: String, hidden: Bool)?
    @Published var inScreenshots = false
    @Published var allowed = true
    @Published var link = ""                           // "Connected to your agent", or what is wrong
    @Published var linked = false
    var ask: () -> Void = {}, reply: () -> Void = {}, files: () -> Void = {}, area: () -> Void = {}, dashboard: () -> Void = {}, cloud: () -> Void = {}, settings: () -> Void = {}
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
                    Button("New Conversation") { voice.newConversation() }
                    Button("Settings…") { shell.close(); shell.settings() }
                    Button("Quit Ghost AI") { shell.quit() }
                } label: { Image(systemName: "ellipsis").font(.system(size: 13, weight: .semibold)).frame(width: 28, height: 28).contentShape(Rectangle()) }
                    .menuStyle(.button).buttonStyle(.plain).menuIndicator(.hidden).foregroundStyle(Ink.dim).fixedSize().accessibilityLabel("More")
            }
            HStack(spacing: 8) {
                Tile(icon: talking ? "stop.fill" : "mic.fill", title: talking ? "Stop listening" : "Talk", sub: shell.talkKey.isEmpty ? "Say it out loud" : shell.talkKey, on: talking) { voice.talk() }
                Tile(icon: "viewfinder", title: "Ask about screen", sub: shell.askKey.isEmpty ? "Opens the question box" : shell.askKey, news: shell.unread.contains(.screen)) { shell.close(); shell.ask() }
            }
            HStack(spacing: 8) {
                Tile(icon: "doc.badge.plus", title: "Ask about a file", sub: "Or drop it on the ghost", news: shell.unread.contains(.file)) { shell.close(); shell.files() }
                Tile(icon: "bubble.left.and.bubble.right", title: "Chat", sub: "The whole conversation") { shell.close(); shell.dashboard() }
            }
            HStack(spacing: 8) {
                Tile(icon: "text.bubble", title: "Reply window", sub: shell.replyKey.isEmpty ? "Type or read" : shell.replyKey, news: shell.unread.contains(.reply)) { shell.close(); shell.reply() }
                Tile(icon: "sparkles", title: "Cloud", sub: voice.cloudOn ? "On, in the reply window" : "Off, not loaded", on: voice.cloudOn) { shell.close(); shell.cloud() }
            }
            VStack(spacing: 0) {
                Line(icon: "waveform", title: "Listen for “Hey Ghost”") { Toggle("Listen for “Hey Ghost”", isOn: $voice.wake).labelsHidden().toggleStyle(.switch).controlSize(.small) }
                Divider()
                Line(icon: "speaker.wave.2", title: "Read replies aloud") { Toggle("Read replies aloud", isOn: $voice.speak).labelsHidden().toggleStyle(.switch).controlSize(.small) }
                Divider()
                Line(icon: "mic", title: "Microphone") { DevicePick(input: true, uid: $voice.micUID, devices: voice.devices) }
                MicMeter(sound: voice.sound)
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

/// Whether Ghost keeps what is asked: the same sign in every box.
struct Kept: View {
    let secret: Bool
    var body: some View {
        HStack(spacing: 5) { Image(systemName: secret ? "lock.fill" : "tray.full.fill").font(.system(size: 9, weight: .semibold)); Text(secret ? "Private" : "Remembered").font(.system(size: 10, weight: .medium)) }
            .foregroundStyle(secret ? Color.green.opacity(0.9) : .orange).padding(.horizontal, 9).frame(height: 22).background(Capsule().fill((secret ? Color.green : .orange).opacity(0.12))).fixedSize()
            .help(secret ? "What you ask now goes with a picture of your screen and is not kept in the agent's memory or diary." : "What you write now is an ordinary message: Ghost keeps it in the conversation and may remember it.")
            .accessibilityElement(children: .ignore).accessibilityLabel(secret ? "Private: not kept in the agent's memory" : "Remembered: Ghost keeps the conversation")
    }
}

/// The slim bar at the top of the screen while someone talks, Ghost works on it, or reads the reply. A click opens it
/// to the whole reply in writing.
struct VoiceBarView: View {
    @ObservedObject var voice: Voice
    @FocusState private var typing: Bool
    private var show: (label: String, text: String, color: Color) {
        if !voice.note.isEmpty, voice.note != voice.failed { return ("Ghost AI", voice.note, .orange) }
        if voice.state == .hearing { return (voice.dictate != nil ? "Hearing your question" : "Hearing you", "…", .red) }
        if voice.speaking { return ("Ghost", voice.reply.isEmpty ? "…" : voice.reply, Look.light) }
        if voice.uploading { return ("Sending the file", voice.draft, Look.light) }
        if voice.idle, !voice.failed.isEmpty { return ("That did not work", voice.failed, .orange) }
        if voice.working { return (voice.step.isEmpty ? "Working on it" : voice.step, voice.said, Look.light) }
        if voice.idle, voice.said.isEmpty, voice.answer.isEmpty { return ("Ghost", "What can I do for you?", Look.light) }
        if voice.idle, !voice.aside { return ("Ghost", voice.answer.isEmpty ? voice.said : VoiceBarView.line(voice.answer), Look.light) }
        return ("Listening", voice.dictate != nil ? "Say your question" : voice.left != nil ? "Waiting for you to speak" : "Say what you want", .red)
    }
    private var thinking: Bool { voice.working && !voice.speaking && voice.state != .listening && voice.state != .hearing }
    /// The written reply as the app draws it: answers about the screen, which no page has, and every reply while the page is not there.
    private var written: some View {
        ScrollViewReader { scroll in
            ScrollView {
                VStack(alignment: .leading, spacing: 12) {
                    ForEach(voice.past) { t in
                        Text(t.said).font(.system(size: 13)).foregroundStyle(.white).textSelection(.enabled).fixedSize(horizontal: false, vertical: true)
                            .padding(.horizontal, 13).padding(.vertical, 8)
                            .background(RoundedRectangle(cornerRadius: 16, style: .continuous).fill(Look.accent.opacity(0.75)))
                            .frame(maxWidth: .infinity, alignment: .trailing).padding(.leading, 60)
                        Reply(text: t.answer).font(.system(size: 13)).textSelection(.enabled).frame(maxWidth: .infinity, alignment: .leading)
                        CopyButton(text: t.answer)
                    }
                    if !voice.said.isEmpty {
                        Text(voice.said).font(.system(size: 13)).foregroundStyle(.white).textSelection(.enabled).fixedSize(horizontal: false, vertical: true)
                            .padding(.horizontal, 13).padding(.vertical, 8)
                            .background(RoundedRectangle(cornerRadius: 16, style: .continuous).fill(Look.accent))
                            .frame(maxWidth: .infinity, alignment: .trailing).padding(.leading, 60)
                    }
                    if voice.answer.isEmpty { if voice.working || !voice.said.isEmpty { Text(voice.working ? (voice.step.isEmpty ? "Working on it…" : voice.step + "…") : voice.failed.isEmpty ? "No reply yet." : "No reply.").font(.system(size: 13)).foregroundStyle(.secondary) } }
                    else {
                        Reply(text: voice.answer).font(.system(size: 13)).textSelection(.enabled).frame(maxWidth: .infinity, alignment: .leading)
                        if !voice.working { CopyButton(text: voice.answer) }
                    }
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
    }
    private var canOpen: Bool { !voice.aside && (!voice.said.isEmpty || !voice.answer.isEmpty) }
    private var mic: Bool { voice.state == .listening || voice.state == .hearing }
    private func tool(_ icon: String, _ help: String, size: CGFloat = 28, on: Bool = false, red: Bool = false, _ act: @escaping () -> Void) -> some View {
        Button(action: act) { Image(systemName: icon).font(.system(size: size * 0.4, weight: .semibold)).foregroundStyle(on || red ? Color.white : .primary).frame(width: size, height: size)
            .background(Circle().fill(red ? AnyShapeStyle(Color.red.opacity(0.75)) : on ? AnyShapeStyle(Look.accent.gradient) : AnyShapeStyle(Color.primary.opacity(0.1)))).contentShape(Circle()) }
            .buttonStyle(.plain).help(help).accessibilityLabel(help)
    }
    /// What runs is ended by this one; the cross only puts the window away.
    @ViewBuilder private func stop(_ size: CGFloat) -> some View {
        if voice.working || voice.speaking || voice.uploading { tool("stop.fill", voice.speaking ? "Stop reading" : voice.uploading ? "Stop sending the file" : "Stop the request (Esc)", size: size, red: true) { voice.stopRun() } }
    }
    private func close(_ size: CGFloat) -> some View {
        tool("xmark", voice.working ? "Close: Ghost goes on, and the ghost in the menu bar tells when the reply is there" : mic ? "Close, and stop listening" : "Close", size: size) { voice.putAway() }
    }
    private var sizeButton: some View {
        tool(voice.mini ? "arrow.up.left.and.arrow.down.right" : "arrow.down.right.and.arrow.up.left", voice.mini ? "Show the replies again" : "Make it small, without the replies", size: voice.mini ? 22 : 28) { voice.mini.toggle() }
    }
    /// The controls while it is minimized.
    private var small: some View {
        let s = show
        return HStack(spacing: 7) {
            Orb(size: 26, ring: .red, progress: mic && !voice.speaking ? voice.left : nil)
            VStack(alignment: .leading, spacing: 1) {
                Text(s.label).font(.system(size: 9, weight: .semibold)).foregroundStyle(s.color).lineLimit(1)
                Text(s.text).font(.system(size: 11)).foregroundStyle(.primary).lineLimit(1).truncationMode(voice.speaking || voice.idle || !voice.note.isEmpty ? .tail : .head)
            }
            Spacer(minLength: 2)
            if voice.idle, !voice.failed.isEmpty { tool("arrow.clockwise", "Try again", size: 22) { voice.again() } }
            stop(22); sizeButton; close(22)
        }
        .padding(.horizontal, 9).frame(height: VoiceBarView.miniLine)
        .contentShape(Rectangle()).onTapGesture { voice.mini = false }.help(!voice.note.isEmpty ? voice.note : !voice.failed.isEmpty ? voice.failed : "Click to show the replies again")
    }
    /// The controls: what Ghost does now, and the buttons.
    private var line: some View {
        let s = show
        return HStack(spacing: 14) {
            Orb(size: 44, ring: .red, progress: mic && !voice.speaking ? voice.left : nil)
            VStack(alignment: .leading, spacing: 3) {
                Text(s.label).font(.system(size: 10, weight: .semibold)).foregroundStyle(s.color).lineLimit(1)
                if voice.note.isEmpty || voice.note == voice.failed && !voice.note.contains("System Settings") {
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
            if thinking { if !voice.open { Thinking() } } else if !voice.idle { Wave(sound: voice.sound, color: voice.speaking ? Look.accent : .primary) }
            if canOpen, !voice.open { Image(systemName: "chevron.down").font(.system(size: 10, weight: .bold)).foregroundStyle(.secondary).accessibilityHidden(true) }
            if voice.escOn { Text("esc").font(.system(size: 10, weight: .medium, design: .rounded)).foregroundStyle(.secondary).padding(.horizontal, 5).padding(.vertical, 2)
                .background(RoundedRectangle(cornerRadius: 5, style: .continuous).strokeBorder(Color.primary.opacity(0.25))).help("Esc stops this, from any app").accessibilityLabel("Escape stops this") }
            HStack(spacing: 8) {
                stop(28)
                if voice.open { tool(voice.pinned ? "pin.fill" : "pin", voice.pinned ? "It stays until you close it. Click to let it leave by itself" : "Keep it open until you close it", on: voice.pinned) { voice.pinned.toggle() }; sizeButton }
                close(28)
            }
        }
        .padding(.horizontal, 14).frame(minHeight: 68).padding(.vertical, voice.note.isEmpty ? 0 : 8)
        .contentShape(Rectangle()).onTapGesture { if canOpen { voice.open.toggle() } }
        .help(canOpen ? (voice.open ? "Click to close the written reply" : "Click to read the whole reply") : "")
        .accessibilityAddTraits(canOpen ? .isButton : [])
    }
    /// The last request has no whole reply. It stays until something else is asked.
    private var broken: some View {
        HStack(spacing: 8) {
            Image(systemName: "exclamationmark.triangle.fill").foregroundStyle(.orange)
            Text(voice.failed).font(.system(size: 12)).lineLimit(3).fixedSize(horizontal: false, vertical: true).textSelection(.enabled)
            Spacer(minLength: 8)
            Button { voice.again() } label: { Label("Try again", systemImage: "arrow.clockwise").font(.system(size: 12, weight: .semibold)).foregroundStyle(.white).padding(.horizontal, 12).frame(height: 28).background(Capsule().fill(Look.accent)) }
                .buttonStyle(.plain).help("Ask this again")
        }.padding(.horizontal, 16).padding(.vertical, 8)
    }
    /// What goes along with the next message besides its words.
    @ViewBuilder private var goes: some View {
        if voice.along {
            VStack(alignment: .leading, spacing: 4) {
                if voice.carried != nil { along("viewfinder", "Your screen question and its answer", "") { voice.leaveOut() } }
                ForEach(voice.tray.files.prefix(4)) { f in along("doc", f.name, f.error) { voice.tray.remove(f.id) } }
                if voice.tray.files.count > 4 { Text("and \(voice.tray.files.count - 4) more").font(.system(size: 11)).foregroundStyle(.secondary) }
            }.padding(.horizontal, voice.mini ? 10 : 16).padding(.top, 8).frame(maxWidth: .infinity, alignment: .leading)
        }
    }
    private func along(_ icon: String, _ name: String, _ problem: String, _ out: @escaping () -> Void) -> some View {
        HStack(spacing: 6) {
            Image(systemName: icon).foregroundStyle(.secondary)
            Text(name).lineLimit(1).truncationMode(.middle)
            if !problem.isEmpty { Text(problem).foregroundStyle(.orange).lineLimit(1) }
            Button(action: out) { Image(systemName: "xmark.circle.fill") }.buttonStyle(.plain).foregroundStyle(.secondary).disabled(voice.uploading).help("Leave it out").accessibilityLabel("Leave out " + name)
        }.font(.system(size: 11)).padding(.horizontal, 9).frame(height: 24).background(Capsule().fill(Color.primary.opacity(0.08)))
    }
    /// The place to type, large and small.
    private var field: some View {
        let empty = voice.draft.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty, mini = voice.mini, size: CGFloat = mini ? 22 : 28
        return HStack(alignment: .bottom, spacing: mini ? 6 : 8) {
            if !mini { tool("plus", "Add a file to the next message") { FileChat.choose { voice.attach($0); voice.focus() } }.disabled(voice.uploading) }
            // (small, the eye is there only while it is lit: a picture never goes without a sign of it)
            if !mini || voice.withScreen {
                let fixed = voice.along
                tool(voice.withScreen ? "eye.fill" : "eye.slash", fixed ? "A picture of the screen can not go with a file or an earlier answer" : voice.withScreen ? "Goes with a picture of your screen, and is not remembered. Click for an ordinary message" : "An ordinary message. Click to send a picture of your screen with it",
                     size: size, on: voice.withScreen) { voice.look(!voice.withScreen) }.disabled(fixed).opacity(fixed ? 0.4 : 1)
            }
            TextField(voice.withScreen ? "Ask about your screen" : voice.working ? "Add something, or ask the next question" : "Type a message", text: $voice.draft, axis: .vertical)
                .textFieldStyle(.plain).font(.system(size: mini ? 12 : 14)).lineLimit(1...(mini ? 3 : 5)).focused($typing).padding(.vertical, mini ? 3 : 5).disabled(voice.uploading).accessibilityLabel("Message")
                .onKeyPress(keys: [.return], phases: .down) { k in
                    guard k.modifiers.contains(.shift) else { return .ignored }
                    NSApp.sendAction(#selector(NSResponder.insertNewlineIgnoringFieldEditor(_:)), to: nil, from: nil)
                    return .handled
                }
                .onSubmit { voice.type() }
            tool(mic ? "stop.fill" : "mic.fill", mic ? "Stop listening" : voice.withScreen ? "Say your question about the screen" : "Say it: a pause sends it", size: size, red: mic) { voice.speakHere() }
            tool("arrow.up", "Send (Return)", size: size, on: !empty) { voice.type() }.disabled(empty || voice.uploading)
        }
        .padding(.leading, mini ? 12 : 14).padding(.trailing, mini ? 9 : 14).padding(.vertical, mini ? 7 : 8).contentShape(Rectangle())
        .onGeometryChange(for: CGRect.self) { $0.frame(in: .global) } action: { voice.fieldAt = $0 }
        .onDisappear { voice.fieldAt = .zero }
        .onChange(of: voice.askFocus) { typing = true }
        .onAppear { if voice.wantsKeys { typing = true } }
        .onChange(of: typing) { if typing { voice.wantsKeys = false } }
    }
    private var footer: some View {
        func word(_ t: String, _ icon: String, _ help: String, hot: Bool = false, _ act: @escaping () -> Void) -> some View {
            Button(action: act) { Label(t, systemImage: icon).font(.system(size: 11, weight: hot ? .semibold : .regular)).contentShape(Rectangle()) }.buttonStyle(.plain).foregroundStyle(hot ? Look.light : .secondary).help(help)
        }
        return HStack(spacing: 16) {
            word("New", "square.and.pencil", "Start a new conversation, here and on the dashboard. The old one is kept") { voice.newConversation(); voice.focus() }
            word("Clear", "eraser", voice.working ? "Not while Ghost works on a request" : "Clears this window. Ghost still remembers the conversation") { voice.clearScreen() }.disabled(voice.working).opacity(voice.working ? 0.4 : 1)
            if voice.seeing, !voice.working, !voice.answer.isEmpty, voice.carried == nil { word("Continue in chat", "arrow.turn.down.right", "Your next message takes this question and its answer along, and Ghost remembers them from then on", hot: true) { voice.carry() } }
            else { word("Open in Chat", "bubble.left.and.bubble.right", "The whole conversation, in its own window") { voice.onCloud() } }
            Spacer()
            Kept(secret: voice.withScreen)
        }.padding(.horizontal, 16).padding(.vertical, 7)
    }
    var body: some View {
        let radius: CGFloat = voice.mini ? 16 : voice.open ? 24 : 34
        VStack(spacing: 0) {
          VStack(spacing: 0) {
            if voice.mini { small } else { line }
            if voice.open, let cloud = voice.cloud {
                Divider()
                PageView(page: cloud, bottom: 0).frame(height: VoiceBarView.cloudTall(voice)).help(voice.mini ? "Click to show the replies again, drag to move the window" : "Click for the whole conversation, drag to move the window")
                    .accessibilityElement().accessibilityLabel("Ghost's cloud").accessibilityAddTraits(.isButton).accessibilityAction { voice.cloudClicked() }
            }
          }
          .onGeometryChange(for: CGRect.self) { $0.frame(in: .global) } action: { voice.gripAt = $0 }
            if voice.open, !voice.mini {
                Divider().onAppear { voice.onOpen() }
                if let page = voice.page, !voice.seeing { PageView(page: page).frame(height: min(VoiceBarView.pageMost(voice.room, cloud: voice.cloud != nil), max(60, voice.pageTall))) } else { written }
                if voice.idle, !voice.failed.isEmpty { broken }
            }
            if voice.open {
                Divider()
                goes
                field
            }
            if voice.open, !voice.mini { Divider(); footer }
        }
        .dropDestination(for: URL.self) { urls, _ in let f = urls.filter(\.isFileURL); if voice.open, !f.isEmpty { voice.attach(f) }; return voice.open && !f.isEmpty }
        .environment(\.reply, ReplyWorld(session: voice.session, enlarge: { voice.enlarge($0) }, say: { voice.say($0) }))
        .frame(width: voice.mini ? VoiceBarView.miniWide : 560).surface(radius)
        .overlay { if thinking { Glow(radius: radius) } }
        .padding(VoiceBarView.margin)                         // room for the light around the edge
        .accessibilityElement(children: .contain).accessibilityLabel("Ghost AI voice")
    }
    static let margin: CGFloat = 16
    /// The cloud takes what a full reply leaves free of the screen, and the reply gives way where that is too little for both.
    static func cloudTall(_ room: CGFloat) -> CGFloat { min(300, max(160, room - 720)) }
    static let miniWide: CGFloat = 250, miniField: CGFloat = 36, miniLine: CGFloat = 42, miniCloud: CGFloat = 140
    /// As it is now; 0 without it.
    static func cloudTall(_ v: Voice) -> CGFloat { !v.open || v.cloud == nil ? 0 : v.mini ? miniCloud : cloudTall(v.room) }
    static func pageMost(_ room: CGFloat, cloud: Bool) -> CGFloat { min(520, max(160, room - 200 - (cloud ? cloudTall(room) : 0))) }
    /// A reply as one line: without the marks of its formatting.
    static func line(_ t: String) -> String {
        t.replacingOccurrences(of: #"```[^\n]*|[*_`#>|]+|^\s*[-•]\s+"#, with: "", options: .regularExpression)
            .replacingOccurrences(of: #"\s*\n+\s*(?:[-•]\s+)?"#, with: " · ", options: .regularExpression).trimmingCharacters(in: .whitespaces)
    }
}
