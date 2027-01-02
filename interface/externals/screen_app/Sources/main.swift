import AVFoundation
import AppKit
import Carbon.HIToolbox
import SwiftUI

/// The voice bar: it may take the keyboard, and does only when text in it is selected.
class BarPanel: NSPanel {
    var field: () -> CGRect = { .zero }                 // the place to type, from the top left
    var onEsc: () -> Void = {}
    /// It is dragged by the cloud and the line under it. Done here and not by macOS: a web page and a button swallow the press that would move a window.
    var grip: () -> CGRect = { .zero }, cloud: () -> CGFloat = { 0 }        // cloud: how far up from the grip's lower edge it goes
    var onCloud: () -> Void = {}, onMoved: (_ done: Bool) -> Void = { _ in }
    var mouse: () -> NSPoint = { NSEvent.mouseLocation }
    private var held: (mouse: NSPoint, origin: NSPoint, cloud: Bool)?, moving = false
    override var canBecomeKey: Bool { true }
    /// True: the event is the dragging's own, and nothing in the window gets it.
    private func drags(_ e: NSEvent) -> Bool {
        switch e.type {
        case .leftMouseDown:
            let p = CGPoint(x: e.locationInWindow.x, y: frame.height - e.locationInWindow.y), g = grip()
            moving = false; held = g.contains(p) ? (mouse(), frame.origin, p.y > g.maxY - cloud()) : nil
            return held?.cloud == true
        case .leftMouseDragged:
            guard let h = held else { return false }
            let m = mouse(), d = CGPoint(x: m.x - h.mouse.x, y: m.y - h.mouse.y)
            if !moving, hypot(d.x, d.y) < 4 { return true }
            moving = true; setFrameOrigin(NSPoint(x: h.origin.x + d.x, y: h.origin.y + d.y)); onMoved(false)
            return true
        case .leftMouseUp:
            guard let h = held else { return false }
            held = nil
            if moving {
                moving = false; onMoved(true)
                // the button or the line that got the press is let go far away from it: no click
                if !h.cloud, let far = NSEvent.mouseEvent(with: .leftMouseUp, location: NSPoint(x: -9999, y: -9999), modifierFlags: [], timestamp: e.timestamp, windowNumber: windowNumber, context: nil, eventNumber: e.eventNumber, clickCount: 1, pressure: 0) { super.sendEvent(far) }
                return true
            }
            if h.cloud { onCloud() }
            return h.cloud
        default: return false
        }
    }
    /// A click where one types takes the keyboard; a click anywhere else in the bar leaves it where it is.
    override func sendEvent(_ e: NSEvent) {
        if drags(e) { return }
        if e.type == .leftMouseDown, field().contains(CGPoint(x: e.locationInWindow.x, y: frame.height - e.locationInWindow.y)) { makeKey() }
        if e.type == .keyDown, e.keyCode == UInt16(kVK_Escape), (firstResponder as? NSTextInputClient)?.hasMarkedText() != true { if !e.isARepeat { onEsc() }; return }
        super.sendEvent(e)
    }
    /// What it takes from the voice part to be dragged and clicked.
    func hold(_ v: Voice) {
        grip = { [weak v] in v?.gripAt ?? .zero }; onCloud = { [weak v] in v?.cloudClicked() }
        cloud = { [weak v] in v.map { VoiceBarView.cloudTall($0) } ?? 0 }
    }
    /// The screen a place (the middle of the top edge) is on; nil when that screen is not there any more.
    static func home(_ top: NSPoint, in screens: [NSRect]) -> NSRect? { screens.first { $0.insetBy(dx: -1, dy: -1).contains(NSPoint(x: top.x, y: top.y - VoiceBarView.margin - 20)) } }
    /// The upper left corner for that place. A window that grew too long for it goes up, as far as the screen allows, and comes back when it is small again.
    /// Where a minimized window goes that was never dragged: the lower right corner.
    static func nook(_ v: NSRect, cloud: Bool) -> NSPoint {
        NSPoint(x: v.maxX - 12 - VoiceBarView.miniWide / 2, y: v.minY + 12 + VoiceBarView.miniLine + VoiceBarView.miniField + 1 + (cloud ? VoiceBarView.miniCloud + 1 : 0) + VoiceBarView.margin)
    }
    static func corner(_ top: NSPoint, size: NSSize, in screens: [NSRect]) -> NSPoint {
        var y = top.y; let m = VoiceBarView.margin
        if let v = home(top, in: screens), y - size.height + m < v.minY { y = max(y, min(v.maxY + m, v.minY + size.height - m)) }
        return NSPoint(x: top.x - size.width / 2, y: y)
    }
}

/// Takes the keyboard without bringing the app to the front: the window being asked about stays in front.
final class AskPanel: NSPanel {
    var onClose: () -> Void = {}
    /// Off: macOS leaves the window out of screenshots, recordings and calls. Our own pictures never hold it either way
    /// (the capture filter leaves this app out).
    var inScreenshots = false { didSet { sharingType = inScreenshots ? .readOnly : .none } }
    override var canBecomeKey: Bool { true }
    override func cancelOperation(_ sender: Any?) { close() }
    override func close() { super.close(); onClose() }
    /// Esc closes wherever the cursor is (a text field would keep it), unless it ends a half-typed character.
    override func sendEvent(_ e: NSEvent) {
        if e.type == .keyDown, e.keyCode == UInt16(kVK_Escape), (firstResponder as? NSTextInputClient)?.hasMarkedText() != true { closeOnce(e); return }
        super.sendEvent(e)
    }
    override func performKeyEquivalent(with e: NSEvent) -> Bool {
        // `characters`: with Command held a Greek or Cyrillic layout gives the Latin letter there
        if e.modifierFlags.intersection([.command, .shift, .option, .control]) == .command, e.characters?.lowercased() == "w" { closeOnce(e); return true }
        return super.performKeyEquivalent(with: e)
    }
    /// A key held down closes one window, not the one behind it as well.
    private func closeOnce(_ e: NSEvent) { if !e.isARepeat { close() } }

    private var fitting = false
    /// The view in the panel, new or made anew, with the top edge where it was and the whole box on the screen.
    func show<V: View>(_ view: V) {
        let top = NSPoint(x: frame.minX, y: frame.maxY), had = contentViewController != nil
        let host = NSHostingController(rootView: view)
        host.sizingOptions = .preferredContentSize
        contentViewController = host
        layoutIfNeeded()
        if had { setFrameTopLeftPoint(top) }
    }
    override func setFrame(_ r: NSRect, display: Bool) {
        super.setFrame(r, display: display)
        if r.size != .zero { keepOnScreen() }
    }
    func keepOnScreen() {
        guard !fitting, !styleMask.contains(.titled), let v = screen?.visibleFrame, frame.minY < v.minY, frame.height <= v.height else { return }
        fitting = true; setFrameOrigin(NSPoint(x: frame.minX, y: v.minY)); fitting = false
    }
}

@MainActor
final class App: NSObject, NSApplicationDelegate, NSMenuItemValidation {
    let watcher = Watcher()
    lazy var chat = Chat(watcher: watcher)
    lazy var eyes = Chat(watcher: watcher)          // what is asked about the screen by voice: a conversation of its own
    let voice = Voice()
    let shell = Shell()
    private var item: NSStatusItem!
    private var popover: AskPanel!
    private var bar: BarPanel!
    private var barTop: NSPoint?                       // the middle of the bar's top edge, on the screen it was shown on
    private lazy var pages = Pages(voice: voice)
    private var talkHotkey: EventHotKeyRef?
    private var talkKeyWorks = false
    private var replyHotkey: EventHotKeyRef?
    private var replyKeyWorks = false
    private var panel: AskPanel!
    private let large = LargeWindow()
    private let pointer = Pointer()
    private var pointing = 0                        // goes up when a ring that is still being placed is not wanted any more
    let files = FileChat()
    private var filePanel: AskPanel!
    private var mouth: CGFloat = 0, chewing: Timer?
    private var settings: NSWindow?
    private var hotkey: EventHotKeyRef?
    private var hotkeyWorks = false
    private let picker = AreaPicker()
    private var unread: Set<Box> = []               // where an answer came while its window was closed
    enum Box { case screen, file, reply }

    func applicationDidFinishLaunching(_ n: Notification) {
        Importer.run()
        item = NSStatusBar.system.statusItem(withLength: NSStatusItem.squareLength)
        item.button?.target = self; item.button?.action = #selector(togglePopover)
        icon()
        buildPopover(); buildBar(); buildFiles()
        panel = AskPanel(contentRect: .zero, styleMask: [.nonactivatingPanel, .borderless], backing: .buffered, defer: false)
        panel.show(PanelView(chat: chat))
        panel.isOpaque = false; panel.backgroundColor = .clear; panel.hasShadow = true
        panel.level = .floating; panel.isMovableByWindowBackground = true; panel.hidesOnDeactivate = false
        panel.collectionBehavior = [.canJoinAllSpaces, .fullScreenAuxiliary]
        panel.inScreenshots = false
        panel.isReleasedWhenClosed = false
        panel.onClose = { [weak self] in self?.chat.closed() }
        chat.close = { [weak self] in self?.panel.close() }
        chat.settings = { [weak self] in self?.openSettings() }
        chat.permission = { [weak self] in self?.permission() }
        chat.selectArea = { [weak self] in self?.selectArea() }
        chat.answered = { [weak self] in guard let self, !self.panel.isVisible else { return }; self.unread.insert(.screen); self.icon() }
        panel.title = "Ghost AI"
        chat.voice = voice
        large.slide = { [weak self] w, x in self?.slide(w, to: x) }
        chat.enlarge = { [weak self] s, c in self?.enlarge(s, c) }
        // on the next turn: New and the toggles forget from inside the view that is replaced
        chat.forgotten = { [weak self] in DispatchQueue.main.async { self.map { $0.panel.show(PanelView(chat: $0.chat)); $0.chat.focusTick += 1 } } }
        chat.pointAt = { [weak self] e, itself in self?.point(e, itself) }
        voice.eyes = eyes
        voice.enlarge = { [weak self] p in self.map { $0.large.show(p, from: $0.bar, inset: VoiceBarView.margin) } }
        files.enlarge = { [weak self] p in self.map { $0.large.show(p, from: $0.filePanel) } }
        voice.sight = { Settings.wholeScreen ? "Looking at the screen" : Watcher.front().map { "Looking at \($0.app)" } ?? "Looking at the screen" }
        eyes.pointAt = { [weak self] e, _ in if let self, !self.voice.away { self.pointAside(e) } }
        eyes.worksOn = { [weak self] in self?.voice.say(Chat.notStopped) }
        eyes.unpoint = { [weak self] in self?.pointing += 1; self?.pointer.hide() }
        voice.unpoint = { [weak self] in self?.eyes.unpoint() }
        chat.unpoint = { [weak self] in self?.pointing += 1; self?.pointer.hide() }
        chat.closeEnlarged = { [weak self] in self?.large.putAway() }
        voice.meterSeen = { [weak self] in self?.popover?.isVisible ?? false }
        voice.onSeen = { [weak self] in guard let self, self.unread.remove(.reply) != nil else { return }; self.icon() }
        voice.onFocus = { [weak self] in if let b = self?.bar, b.isVisible { b.makeKey() } }
        for p in [panel, filePanel, popover, bar] as [NSPanel] { p.canHide = false }      // ⌘H is for the chat window: Ghost stays within reach
        voice.onUnread = { [weak self] in self?.unread.insert(.reply); self?.icon() }
        NSApp.mainMenu = mainMenu()
        NSApp.servicesProvider = self; NSUpdateDynamicServices()
        registerHotkey()
        watcher.start()
        _ = Words.ready                                 // the system prepares its text reading now, not at the first question
        voice.onActive = { [weak self] in self?.showBar() }
        voice.onState = { [weak self] in self?.icon() }
        pages.settings = { [weak self] in self?.openSettings() }
        voice.onEsc = { [weak self] on in self?.escKey(on) }
        voice.pointerOnBar = { [weak self] in guard let b = self?.bar, b.isVisible else { return false }; return b.frame.insetBy(dx: VoiceBarView.margin, dy: VoiceBarView.margin).contains(NSEvent.mouseLocation) }
        voice.start()
        NotificationCenter.default.addObserver(forName: AVCaptureDevice.wasConnectedNotification, object: nil, queue: .main) { [weak self] _ in MainActor.assumeIsolated { self?.voice.devicesChanged() } }
        NotificationCenter.default.addObserver(forName: AVCaptureDevice.wasDisconnectedNotification, object: nil, queue: .main) { [weak self] _ in MainActor.assumeIsolated { self?.voice.devicesChanged() } }
        if !CGPreflightScreenCaptureAccess() { CGRequestScreenCaptureAccess() }
        if Settings.address.isEmpty || Settings.key.isEmpty { openSettings() }
    }

    // MARK: the panel under the menu-bar ghost

    private func buildPopover() {
        popover = AskPanel(contentRect: .zero, styleMask: [.nonactivatingPanel, .borderless], backing: .buffered, defer: false)
        popover.isOpaque = false; popover.backgroundColor = .clear; popover.hasShadow = true
        popover.level = .popUpMenu; popover.hidesOnDeactivate = false; popover.isReleasedWhenClosed = false
        popover.collectionBehavior = [.canJoinAllSpaces, .fullScreenAuxiliary]; popover.inScreenshots = false
        popover.title = "Ghost AI"
        let host = NSHostingController(rootView: PopoverView(voice: voice, shell: shell))
        host.sizingOptions = .preferredContentSize
        popover.contentViewController = host
        shell.ask = { [weak self] in self?.toggle() }
        shell.reply = { [weak self] in self?.openReply() }
        shell.files = { [weak self] in self?.showFiles() }
        shell.area = { [weak self] in self?.selectArea() }
        shell.dashboard = { [weak self] in self?.pages.openChat() }
        shell.cloud = { [weak self] in self?.pages.toggleCloud() }
        shell.settings = { [weak self] in self?.openSettings() }
        shell.quit = { NSApp.terminate(nil) }
        shell.close = { [weak self] in self?.popover.close() }
        shell.screenshots = { [weak self] in self?.screenshots() }
        shell.permission = { [weak self] in self?.permission() }
        shell.hide = { [weak self] bundle, hide in
            if hide { if !Settings.userHidden.contains(bundle) { Settings.userHidden.append(bundle); self?.watcher.forget() } } else { Settings.userHidden.removeAll { $0 == bundle } }
            self?.fillShell()
        }
        // a click anywhere else puts it away, as a menu would
        NotificationCenter.default.addObserver(forName: NSWindow.didResignKeyNotification, object: popover, queue: .main) { [weak self] _ in
            MainActor.assumeIsolated { if self?.popover.attachedSheet == nil { self?.popover.close() } }
        }
    }
    private func fillShell() {
        shell.askKey = hotkeyWorks ? Settings.hotKeys[Settings.hotKey].name : ""
        shell.talkKey = talkKeyWorks ? Settings.talkKeys[Settings.talkKey].name : ""
        shell.replyKey = replyKeyWorks ? Settings.replyKeys[Settings.replyKey].name : ""
        shell.unread = unread
        shell.inScreenshots = panel.inScreenshots
        shell.allowed = CGPreflightScreenCaptureAccess()
        shell.front = Watcher.front().flatMap { f in Settings.builtInHidden.contains(f.bundle) ? nil : (f.app, f.bundle, Settings.userHidden.contains(f.bundle)) }
    }
    @objc func togglePopover() {
        if popover.isVisible { popover.close(); return }
        fillShell(); shell.check(); voice.devicesChanged()
        popover.layoutIfNeeded()
        if let b = item.button?.window?.frame, let s = item.button?.window?.screen ?? NSScreen.main {
            let w = popover.frame.width, x = min(max(b.midX - w / 2, s.visibleFrame.minX + 8), s.visibleFrame.maxX - w - 8)
            popover.setFrameTopLeftPoint(NSPoint(x: x, y: b.minY - 6))
        }
        popover.makeKeyAndOrderFront(nil)
    }

    // MARK: files

    private func buildFiles() {
        filePanel = AskPanel(contentRect: .zero, styleMask: [.nonactivatingPanel, .borderless], backing: .buffered, defer: false)
        filePanel.isOpaque = false; filePanel.backgroundColor = .clear; filePanel.hasShadow = true
        filePanel.level = .floating; filePanel.isMovableByWindowBackground = true; filePanel.hidesOnDeactivate = false
        filePanel.collectionBehavior = [.canJoinAllSpaces, .fullScreenAuxiliary]; filePanel.inScreenshots = false
        filePanel.isReleasedWhenClosed = false; filePanel.title = "Ghost AI files"
        filePanel.show(FilesView(chat: files))
        files.voice = voice
        files.close = { [weak self] in self?.filePanel.close() }
        files.settings = { [weak self] in self?.openSettings() }
        files.answered = { [weak self] in guard let self, !self.filePanel.isVisible else { return }; self.unread.insert(.file); self.icon() }
        guard let b = item.button else { return }
        let mouthful = DropView(frame: b.bounds)
        mouthful.autoresizingMask = [.width, .height]
        mouthful.over = { [weak self] on in guard let self, self.chewing == nil else { return }; self.mouth = on ? 1 : 0; self.icon() }
        mouthful.fed = { [weak self] urls, temporary in self?.feed(urls, temporary: temporary) }
        mouthful.refused = { [weak self] why in self?.files.notice = why; self?.showFiles() }
        b.addSubview(mouthful)
    }
    /// The ghost eats: three bites, then the window with what it got.
    private func feed(_ urls: [URL], temporary: Bool) {
        files.add(urls, temporary: temporary)
        chewing?.invalidate()
        var bites: [CGFloat] = [0.15, 0.7, 0.15, 0.7, 0.15, 0.5, 0]
        chewing = Timer.scheduledTimer(withTimeInterval: 0.12, repeats: true) { [weak self] t in
            MainActor.assumeIsolated {
                guard let self else { t.invalidate(); return }
                self.mouth = bites.removeFirst(); self.icon()
                if bites.isEmpty { t.invalidate(); self.chewing = nil }
            }
        }
        showFiles()
    }
    func showFiles() {
        unread.remove(.file); icon()
        if !filePanel.isVisible, let s = NSScreen.screens.first(where: { $0.frame.contains(NSEvent.mouseLocation) }) ?? NSScreen.main {
            let f = s.visibleFrame
            files.tallest = min(760, (f.height * 0.8).rounded())
            filePanel.show(FilesView(chat: files))
            filePanel.setFrameTopLeftPoint(NSPoint(x: f.midX - filePanel.frame.width / 2, y: f.maxY - f.height * 0.1))
            filePanel.keepOnScreen()
            if let x = large.aside(filePanel.frame, inset: 0, in: f) { slide(filePanel, to: x) }
        }
        filePanel.makeKeyAndOrderFront(nil)
        files.focusTick += 1
    }

    // MARK: selected text

    /// "Ask Ghost" in another app's Services menu (Info.plist names this function).
    @objc func askGhost(_ board: NSPasteboard, userData: String, error: AutoreleasingUnsafeMutablePointer<NSString>) {
        guard let t = board.string(forType: .string), !t.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty else { error.pointee = "No text is selected."; return }
        let app = NSWorkspace.shared.frontmostApplication?.localizedName ?? ""
        if picker.active { picker.finish(nil) }
        chat.take(t, from: app)
        if panel.isVisible { panel.makeKeyAndOrderFront(nil) } else { toggle() }
    }

    // MARK: the voice bar

    private func buildBar() {
        bar = BarPanel(contentRect: .zero, styleMask: [.nonactivatingPanel, .borderless], backing: .buffered, defer: false)
        bar.field = { [weak self] in self?.voice.fieldAt ?? .zero }
        bar.hold(voice)
        bar.onMoved = { [weak self] done in
            guard let self else { return }
            self.barTop = NSPoint(x: self.bar.frame.midX, y: self.bar.frame.maxY)
            if done { if self.voice.mini { Settings.miniPlace = self.barTop } else { Settings.barPlace = self.barTop }; if let v = self.bar.screen?.visibleFrame { self.voice.room = v.height } }
        }
        voice.typingNow = { [weak self] in self?.bar.isKeyWindow ?? false }
        bar.onEsc = { [weak self] in self?.voice.stopNow() }
        bar.becomesKeyOnlyIfNeeded = true                   // only to select text of the written reply
        bar.isOpaque = false; bar.backgroundColor = .clear; bar.hasShadow = true
        bar.level = .statusBar; bar.hidesOnDeactivate = false; bar.isReleasedWhenClosed = false
        bar.collectionBehavior = [.canJoinAllSpaces, .fullScreenAuxiliary, .stationary]; bar.sharingType = .none
        bar.title = "Ghost AI voice"; bar.appearance = NSAppearance(named: .darkAqua)       // as the page in it, which is always dark
        let host = NSHostingController(rootView: VoiceBarView(voice: voice))
        host.sizingOptions = .preferredContentSize
        bar.contentViewController = host
        // each size has its place: the window goes there with its next change of size, which follows at once
        voice.onMini = { [weak self] in
            guard let self, let here = self.bar.screen ?? NSScreen.main else { return }
            let all = NSScreen.screens.map(\.visibleFrame), f = here.visibleFrame
            func there(_ p: NSPoint?) -> NSPoint? { p.flatMap { BarPanel.home($0, in: all) != nil ? $0 : nil } }
            self.barTop = self.voice.mini ? there(Settings.miniPlace) ?? BarPanel.nook(f, cloud: self.voice.cloud != nil) : there(Settings.barPlace) ?? NSPoint(x: f.midX, y: f.maxY - 10 + VoiceBarView.margin)
        }
        // it grows downwards when it is opened to the whole reply: the top stays where it is
        NotificationCenter.default.addObserver(forName: NSWindow.didResizeNotification, object: bar, queue: .main) { [weak self] _ in
            MainActor.assumeIsolated { guard let self, let top = self.barTop else { return }; self.bar.setFrameTopLeftPoint(BarPanel.corner(top, size: self.bar.frame.size, in: NSScreen.screens.map(\.visibleFrame))) }
        }
    }
    /// Shown while there is something to see, where it was dragged to, or else on the screen the pointer is on; it never takes the keyboard.
    private func showBar() {
        icon()
        guard voice.active else { bar.orderOut(nil); return }
        guard !bar.isVisible else { return }
        let all = NSScreen.screens.map(\.visibleFrame), put = Settings.barPlace.flatMap { p in BarPanel.home(p, in: all).map { (p, $0) } }
        if let f = put?.1 ?? (NSScreen.screens.first(where: { $0.frame.contains(NSEvent.mouseLocation) }) ?? NSScreen.main)?.visibleFrame {
            voice.room = f.height; bar.layoutIfNeeded()
            barTop = put?.0 ?? NSPoint(x: f.midX, y: f.maxY - 10 + VoiceBarView.margin)
            bar.setFrameTopLeftPoint(BarPanel.corner(barTop!, size: bar.frame.size, in: all))
            if let x = large.aside(bar.frame, inset: VoiceBarView.margin, in: f) { slide(bar, to: x) }      // a picture is still open there
        }
        bar.orderFrontRegardless()
    }

    // MARK: the chat window

    /// The reply window, ready to be typed in. Its key again, from inside it, closes it.
    private func openReply(byKey: Bool = false) {
        if byKey, voice.open, bar.isKeyWindow { voice.putAway(); return }
        if byKey, voice.open, bar.isVisible { voice.focus() } else { voice.show() }
        DispatchQueue.main.async { [weak self] in if let b = self?.bar, b.isVisible { b.makeKey() } }      // (after the panel is gone: it had the keyboard)
    }

    /// Shown while the chat window is open: only then the app has a Dock icon and a menu bar. ⌘V, ⌘C and ⌘A reach a text field only through it, always.
    func mainMenu() -> NSMenu {
        func menu(_ t: String, _ items: [NSMenuItem]) -> NSMenuItem { let m = NSMenu(title: t), i = NSMenuItem(); items.forEach(m.addItem); i.submenu = m; return i }
        func item(_ t: String, _ a: Selector, _ k: String = "", mine: Bool = false) -> NSMenuItem { let i = NSMenuItem(title: t, action: a, keyEquivalent: k); if mine { i.target = self }; return i }
        let window = menu("Window", [item("Minimize", #selector(NSWindow.performMiniaturize(_:)), "m"), item("Zoom", #selector(NSWindow.performZoom(_:)))]), bar = NSMenu()
        [menu("Ghost AI", [item("About Ghost AI", #selector(about), mine: true), .separator(), item("Settings…", #selector(openSettings), ",", mine: true), .separator(),
                           item("Hide Ghost AI", #selector(hideApp), "h", mine: true), .separator(), item("Quit Ghost AI", #selector(quit), "q", mine: true)]),
         menu("File", [item("Close", #selector(NSWindow.performClose(_:)), "w")]), editMenu(), window].forEach(bar.addItem)
        NSApp.windowsMenu = window.submenu
        return bar
    }
    /// From a box that only borrows the keyboard, ⌘Q and ⌘H are meant for the app in front, not for this one.
    func validateMenuItem(_ i: NSMenuItem) -> Bool { i.action == #selector(quit) || i.action == #selector(hideApp) ? NSApp.activationPolicy() == .regular && NSApp.isActive : true }
    @objc func hideApp() { NSApp.hide(nil) }
    @objc func about() { NSApp.activate(ignoringOtherApps: true); NSApp.orderFrontStandardAboutPanel(nil) }
    private func editMenu() -> NSMenuItem {
        let edit = NSMenu(title: "Edit")
        for (t, a, k) in [("Undo", "undo:", "z"), ("Redo", "redo:", "Z"), ("Cut", "cut:", "x"), ("Copy", "copy:", "c"), ("Paste", "paste:", "v"), ("Select All", "selectAll:", "a")] {
            edit.addItem(withTitle: t, action: Selector((a)), keyEquivalent: k)
        }
        let i = NSMenuItem(); i.submenu = edit
        return i
    }

    private func icon() {
        let live = voice.state == .listening || voice.state == .hearing
        item.button?.image = Look.menuBar(dot: !unread.isEmpty || live, mouth: mouth)
        item.button?.contentTintColor = live ? .systemRed : nil
    }

    /// The box steps aside while an area is marked, and comes back with it.
    @objc func selectArea() {
        let was = panel.isVisible
        panel.orderOut(nil); large.putAway()
        picker.start { [weak self] r in
            guard let self else { return }
            guard let (rect, id) = r else { if was { self.reopen() }; return }
            Task { @MainActor in
                var problem = ""
                do { self.chat.pin(try await self.watcher.area(rect, on: id)) } catch { problem = "No picture of the area: " + error.localizedDescription }
                self.reopen(); self.chat.choiceChanged(); self.chat.notice = problem
                if let s = self.chat.pinned { self.chat.show(s) }
            }
        }
    }
    private func reopen() { if panel.isVisible { panel.makeKey() } else { toggle() } }

    @objc func toggle() {
        if picker.active { picker.finish(nil); return }          // the key during marking cancels it
        if panel.isVisible {                            // back to it after clicking elsewhere; closed only from itself
            if panel.isKeyWindow { panel.close() } else { panel.makeKey(); chat.focusTick += 1 }
            return
        }
        chat.refreshTarget()
        if let s = NSScreen.screens.first(where: { $0.frame.contains(NSEvent.mouseLocation) }) ?? NSScreen.main {
            let f = s.visibleFrame
            chat.tallest = min(760, (f.height * 0.8).rounded())
            panel.show(PanelView(chat: chat))
            panel.setFrameTopLeftPoint(NSPoint(x: f.midX - panel.frame.width / 2, y: f.maxY - f.height * 0.1))
            panel.keepOnScreen()
        }
        panel.makeKeyAndOrderFront(nil)
        unread.remove(.screen); icon()
        chat.focusTick += 1
        chat.opened()
    }

    /// The ring at the place an answer names, with the box out of its way. When the screen no longer shows it, the
    /// place is marked in the picture instead: at once when it was asked for, with a word about it when not.
    private func point(_ e: Exchange, _ itself: Bool) {
        guard let p = e.point, let s = e.seen, panel.isVisible, !(itself && chat.working) else { return }
        pointing += 1                                           // (an older search, or the voice's round, gives way)
        let begun = watcher.epoch, mine = pointing
        Task {
            let at = await watcher.find(p, in: s)
            guard watcher.epoch == begun, pointing == mine, panel.isVisible, !(itself && chat.working) else { return }       // closed, or asked on, meanwhile
            if let at {
                let q = NSPoint(x: at.x, y: (NSScreen.screens.first?.frame.height ?? 0) - at.y), home = NSScreen.screens.first { NSMouseInRect(q, $0.frame, false) }
                if let v = home?.visibleFrame, let to = Pointer.aside(panel.frame, from: q, in: v) {
                    large.putAway()
                    if to != panel.frame.origin { panel.setFrame(NSRect(origin: to, size: panel.frame.size), display: true, animate: !NSWorkspace.shared.accessibilityDisplayShouldReduceMotion) }
                    pointer.show(at, label: e.places.count > 1 ? "\(e.showing + 1) of \(e.places.count)" + (p.label.isEmpty ? "" : ": " + p.label) : p.label, shared: panel.inScreenshots)
                    return
                }
            }
            let known = await s.exact(p)?.0
            guard watcher.epoch == begun, pointing == mine, panel.isVisible else { return }
            if itself { chat.notice = known == nil ? App.unread(p) : "The screen has changed since. “Show where” marks the place in the picture." }
            else if known == nil { chat.notice = App.unread(p) } else { enlarge(s, e.shots.first?.caption ?? s.caption(now: Date()), mark: known) }
        }
    }

    /// The ring for a question asked by voice: the question box is not needed for it, and the voice bar goes out of its way.
    /// Several places are shown one after another: each while it is read aloud, or for a few seconds when nothing is.
    private func pointAside(_ e: Exchange) {
        var all = e.places
        if all.count > 1 { for i in all.indices { all[i].told = voice.spoken(all[i].told) } }
        guard !all.isEmpty, let s = e.seen else { return }
        let begun = watcher.epoch, mine = pointing
        let places = all
        func wanted() -> Bool { watcher.epoch == begun && pointing == mine && !eyes.working }
        Task {
            var tour = Tour(places), up = false, any = false, lost: Point?
            while wanted() {
                if up, !pointer.visible { return }                      // a click or a scroll took the ring away
                if places.count > 1, voice.silenced { pointer.hide(); return }
                if let i = tour.next(reading: voice.reading, clip: voice.clip, now: Date()) {
                    let p = places[i], at = await watcher.find(p, in: s)
                    guard wanted(), !(up && !pointer.visible) else { return }
                    if let at {
                        ring(at, places.count > 1 ? "\(i + 1) of \(places.count)" + (p.label.isEmpty ? "" : ": " + p.label) : p.label, more: !tour.over)
                        up = true; any = true; tour.shown(Date())
                    } else { lost = p; pointer.hide(); up = false }     // not the last place's ring while this one is told
                }
                if tour.over { break }
                try? await Task.sleep(for: .milliseconds(80))
            }
            guard wanted(), !any, let lost else { return }
            let known = await s.exact(lost) != nil
            guard wanted() else { return }
            voice.say(known ? "The screen has changed since, so the place is not marked. Ask again." : App.unread(lost))
        }
    }
    private func ring(_ at: CGPoint, _ label: String, more: Bool) {
        let q = NSPoint(x: at.x, y: (NSScreen.screens.first?.frame.height ?? 0) - at.y)
        if let v = NSScreen.screens.first(where: { NSMouseInRect(q, $0.frame, false) })?.visibleFrame {
            if bar.isVisible, let to = Pointer.aside(bar.frame, from: q, in: v), to != bar.frame.origin {
                barTop = NSPoint(x: to.x + bar.frame.width / 2, y: to.y + bar.frame.height); bar.setFrameOrigin(to)
            }
            if panel.isVisible, let to = Pointer.aside(panel.frame, from: q, in: v), to != panel.frame.origin { panel.setFrameOrigin(to) }
        }
        pointer.show(at, label: label, shared: panel.inScreenshots, more: more)
    }

    private static func unread(_ p: Point) -> String { "“\(p.label.prefix(40))” could not be found on the screen, so nothing is marked." }

    private func enlarge(_ s: Shot, _ caption: String, mark: Point? = nil) { if let i = s.image { large.show(Large(image: i, title: caption, mark: mark), from: panel) } }
    private func slide(_ w: NSWindow, to x: CGFloat) {
        if w === bar, let t = barTop { barTop = NSPoint(x: x + w.frame.width / 2, y: t.y) }
        w.setFrameOrigin(NSPoint(x: x, y: w.frame.minY))
    }
    static func share(_ on: Bool, _ windows: [NSWindow?]) {
        for w in windows { if let p = w as? AskPanel { p.inScreenshots = on } else { w?.sharingType = on ? .readOnly : .none } }
    }
    /// The menu's switch, for every window but the settings (they are where the key is typed). Off again at each start.
    @objc func screenshots() {
        let on = !panel.inScreenshots
        App.share(on, [panel, large.window, filePanel, popover, bar]); large.inScreenshots = on
        pointer.hide()                                  // (a ring takes the setting when it is drawn)
        fillShell()
    }
    @objc func permission() {
        CGRequestScreenCaptureAccess()
        NSWorkspace.shared.open(URL(string: "x-apple.systempreferences:com.apple.preference.security?Privacy_ScreenCapture")!)
    }
    @objc func openSettings() {
        settings?.close()
        let w = NSWindow(contentViewController: NSHostingController(rootView: SettingsView(f: SettingsForm(), saved: { [weak self] in
            guard let self else { return nil }
            self.watcher.forget(); self.voice.devicesChanged()
            let box = self.registerHotkey()
            if box && !self.talkKeyWorks {
                let t = Settings.talkKeys[Settings.talkKey], a = Settings.hotKeys[Settings.hotKey]
                return t.code == a.code && t.mods == a.mods ? "The same key can't both ask about the screen and talk: \(t.name) asks. Choose another key to talk."
                    : "The key to talk, \(t.name), is taken by another app. Choose another one."
            }
            if box && !self.replyKeyWorks { return "The key for the reply window, \(Settings.replyKeys[Settings.replyKey].name), is used already, here or by another app. Choose another one." }
            return box ? nil : "That key is taken by another app. The box still opens with \(Settings.hotKeys[Settings.hotKey].name)."
        }) { [weak self] in self?.settings?.close() }))
        w.title = "Ghost AI Settings"; w.styleMask = [.titled, .closable]; w.isReleasedWhenClosed = false; w.isRestorable = false; w.sharingType = .none
        settings = w
        NSApp.activate(ignoringOtherApps: true); w.center(); w.makeKeyAndOrderFront(nil)
    }
    @objc func quit() { NSApp.terminate(nil) }

    /// Esc belongs to Ghost only while it reads through loudspeakers (no word can stop it then), while the agent
    /// works on a spoken request and while Ghost listens: the bar has no keyboard of its own. For that time the app in front does not get the key.
    private var escHotkey: EventHotKeyRef?
    /// The hot key takes Esc from the app's own windows too: the question box still closes with it, a half-typed
    /// character is still given up, the settings still cancel.
    func escToOwnWindow() {
        guard NSApp.isActive || NSApp.keyWindow is NSPanel, let w = NSApp.keyWindow, w.isVisible,
              let e = NSEvent.keyEvent(with: .keyDown, location: .zero, modifierFlags: [], timestamp: ProcessInfo.processInfo.systemUptime, windowNumber: w.windowNumber,
                                       context: nil, characters: "\u{1B}", charactersIgnoringModifiers: "\u{1B}", isARepeat: false, keyCode: UInt16(kVK_Escape)) else { return }
        w.sendEvent(e)
    }
    func escKey(_ on: Bool) {
        if let h = escHotkey { UnregisterEventHotKey(h); escHotkey = nil }
        guard on else { return }
        registerHandler()
        RegisterEventHotKey(UInt32(kVK_Escape), 0, EventHotKeyID(signature: 0x47485343, id: 3), GetApplicationEventTarget(), 0, &escHotkey)
    }

    /// ⌃⌥S, through the hot-key service: it needs no permission to watch the keyboard.
    private var handler = false
    private var lastKey = Settings.hotKey
    /// The key chosen in the settings; one taken by another app gives way to the one before it.
    private func registerHandler() {
        if !handler {
            handler = true
            var spec = EventTypeSpec(eventClass: OSType(kEventClassKeyboard), eventKind: UInt32(kEventHotKeyPressed))
            InstallEventHandler(GetApplicationEventTarget(), { _, ev, me in
                let app = Unmanaged<App>.fromOpaque(me!).takeUnretainedValue()
                var id = EventHotKeyID()
                GetEventParameter(ev, EventParamName(kEventParamDirectObject), EventParamType(typeEventHotKeyID), nil, MemoryLayout<EventHotKeyID>.size, nil, &id)
                MainActor.assumeIsolated { if id.id == 3 { let typing = app.bar.isKeyWindow || app.large.window?.isKeyWindow == true      // (a picture beside a reply that is read: the next Esc closes it)
                    app.voice.esc(); if !typing { app.escToOwnWindow() } } else if id.id == 2 { app.voice.talk() } else if id.id == 4 { app.openReply(byKey: true) } else { app.toggle() } }
                return noErr
            }, 1, &spec, Unmanaged.passUnretained(self).toOpaque(), nil)
        }
    }
    @discardableResult func registerHotkey() -> Bool {
        registerHandler()
        if let h = hotkey { UnregisterEventHotKey(h); hotkey = nil }
        if let h = talkHotkey { UnregisterEventHotKey(h); talkHotkey = nil }
        if let h = replyHotkey { UnregisterEventHotKey(h); replyHotkey = nil }
        defer {                                             // talking gets its key after the question box: the same key goes to the box
            let t = Settings.talkKeys[Settings.talkKey], a = Settings.hotKeys[Settings.hotKey]
            talkKeyWorks = !(hotkeyWorks && t.code == a.code && t.mods == a.mods) && RegisterEventHotKey(UInt32(t.code), UInt32(t.mods), EventHotKeyID(signature: 0x47485343, id: 2),
                GetApplicationEventTarget(), OptionBits(kEventHotKeyExclusive), &talkHotkey) == noErr
            let r = Settings.replyKeys[Settings.replyKey]
            replyKeyWorks = !(hotkeyWorks && r.code == a.code && r.mods == a.mods) && RegisterEventHotKey(UInt32(r.code), UInt32(r.mods), EventHotKeyID(signature: 0x47485343, id: 4),
                GetApplicationEventTarget(), OptionBits(kEventHotKeyExclusive), &replyHotkey) == noErr
        }
        let k = Settings.hotKeys[Settings.hotKey]
        // exclusive: an app that asks for it later gets an error. One that holds it without asking for that cannot
        // be seen from here (measured: both get it, and both react).
        func take(_ k: (name: String, code: Int, mods: Int)) -> Bool {
            RegisterEventHotKey(UInt32(k.code), UInt32(k.mods), EventHotKeyID(signature: 0x47485343, id: 1),
                                GetApplicationEventTarget(), OptionBits(kEventHotKeyExclusive), &hotkey) == noErr
        }
        if take(k) { hotkeyWorks = true; lastKey = Settings.hotKey; return true }
        if lastKey != Settings.hotKey { Settings.hotKey = lastKey; hotkeyWorks = take(Settings.hotKeys[lastKey]); return false }
        hotkeyWorks = false
        return false
    }
}

/// `install.sh` leaves the address and key in a file only the user can read; they move to the settings and the
/// Keychain at the next start, and the file is deleted.
enum Importer {
    static func run() {
        for name in ["Ghost AI", "Ghost Screen"] {              // (the second: an install made before the app was renamed)
            let f = FileManager.default.homeDirectoryForCurrentUser.appendingPathComponent("Library/Application Support/\(name)/setup.json")
            guard let d = try? Data(contentsOf: f), let o = try? JSONSerialization.jsonObject(with: d) as? [String: String] else { continue }
            if let a = o["address"] { Settings.address = a }
            if let a = o["dashboard"] { Settings.dashboard = a }
            if o["key"] == nil || Settings.setKey(o["key"]!) { try? FileManager.default.removeItem(at: f) }
        }
    }
}

if CommandLine.arguments.contains("--self-test") {
    Task { @MainActor in exit(await SelfTest.run()) }
    RunLoop.main.run()
}
if let i = CommandLine.arguments.firstIndex(of: "--icons"), CommandLine.arguments.count > i + 1 {
    exit(MainActor.assumeIsolated { Look.writeIcons(CommandLine.arguments[i + 1]) } ? 0 : 1)
}
if let i = CommandLine.arguments.firstIndex(of: "--marker"), CommandLine.arguments.count > i + 5 {
    let a = Array(CommandLine.arguments[(i + 1)...])
    MainActor.assumeIsolated { CaptureCheck.marker(a[0], NSRect(x: Double(a[1])!, y: Double(a[2])!, width: Double(a[3])!, height: Double(a[4])!)) }
    NSApplication.shared.run()
}
if let i = CommandLine.arguments.firstIndex(of: "--check-capture"), CommandLine.arguments.count > i + 1 {
    let path = CommandLine.arguments[i + 1]
    Task { @MainActor in NSApplication.shared.setActivationPolicy(.accessory); await CaptureCheck.run(path); exit(0) }
    NSApplication.shared.run()
}
if let i = CommandLine.arguments.firstIndex(of: "--check-mic"), CommandLine.arguments.count > i + 1 {
    let path = CommandLine.arguments[i + 1]
    Task { @MainActor in NSApplication.shared.setActivationPolicy(.accessory); await MicCheck.run(path, uid: CommandLine.arguments.count > i + 2 ? CommandLine.arguments[i + 2] : nil); exit(0) }
    NSApplication.shared.run()
}
MainActor.assumeIsolated {
    let delegate = App()
    NSApplication.shared.delegate = delegate
    NSApplication.shared.setActivationPolicy(.accessory)
    withExtendedLifetime(delegate) { NSApplication.shared.run() }
}
