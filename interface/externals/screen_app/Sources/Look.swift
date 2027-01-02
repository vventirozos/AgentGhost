import AppKit
import SwiftUI

/// The ghost, drawn: one shape for the menu bar, the question box and the app's icon.
struct Ghost: Shape {
    var small = false                // the menu bar: larger eyes, no arms, no mouth
    func path(in r: CGRect) -> Path {
        let k = min(r.width, r.height) / 100
        let t = CGAffineTransform(translationX: r.midX - 50 * k, y: r.midY - 50 * k).scaledBy(x: k, y: k)
        func p(_ x: CGFloat, _ y: CGFloat) -> CGPoint { CGPoint(x: x, y: y) }
        let l: CGFloat = small ? 14 : 22, w = 100 - l, third = (w - l) / 3
        var b = Path()
        b.move(to: p(l, 46))
        b.addCurve(to: p(50, 6), control1: p(l, 22), control2: p(34, 6))
        b.addCurve(to: p(w, 46), control1: p(66, 6), control2: p(w, 22))
        if !small {                                         // an arm: out, round, and back
            b.addCurve(to: p(95, 44), control1: p(82, 50), control2: p(87, 40))
            b.addCurve(to: p(w, 68), control1: p(101, 48), control2: p(92, 64))
        }
        b.addLine(to: p(w, 88))
        for i in 0..<3 {                                    // the hem
            let x = w - CGFloat(i) * third
            b.addCurve(to: p(x - third, 88), control1: p(x - third * 0.2, 99), control2: p(x - third * 0.8, 99))
            if i < 2 { b.addQuadCurve(to: p(x - third - 0.01, 88), control: p(x - third, 82)) }
        }
        if !small {
            b.addLine(to: p(l, 68))
            b.addCurve(to: p(5, 44), control1: p(8, 64), control2: p(-1, 48))
            b.addCurve(to: p(l, 46), control1: p(13, 40), control2: p(18, 50))
        }
        b.closeSubpath()
        return b.applying(t)
    }
    static func face(_ r: CGRect, small: Bool) -> Path {
        let k = min(r.width, r.height) / 100
        func oval(_ x: CGFloat, _ y: CGFloat, _ w: CGFloat, _ h: CGFloat) -> CGRect {
            CGRect(x: r.midX + (x - 50 - w / 2) * k, y: r.midY + (y - 50 - h / 2) * k, width: w * k, height: h * k)
        }
        var f = Path()
        let e: (CGFloat, CGFloat, CGFloat) = small ? (14, 15, 22) : (10, 11, 17)
        f.addEllipse(in: oval(50 - e.0, 40, e.1, e.2)); f.addEllipse(in: oval(50 + e.0, 40, e.1, e.2))
        if !small { f.addEllipse(in: oval(50, 60, 8, 10)) }
        return f
    }
}

enum Look {
    static let light = Color(red: 0.66, green: 0.57, blue: 1)             // the same for small words on a dark window
    static let accent = Color(red: 0.45, green: 0.35, blue: 0.80)          // the web page's violet, a little stronger

    /// `mouth`: how far it is open, 0 to 1, while a file is held over it and while it eats.
    /// The menu bar's picture: black and clear only, the system colours it.
    static func menuBar(dot: Bool = false, mouth: CGFloat = 0) -> NSImage {
        let i = NSImage(size: NSSize(width: 18, height: 18), flipped: true) { r in
            guard let c = NSGraphicsContext.current?.cgContext else { return false }
            c.addPath(Ghost(small: true).path(in: r).cgPath); c.fillPath()
            c.setBlendMode(.clear)
            c.addPath(Ghost.face(r, small: true).cgPath); c.fillPath()
            if mouth > 0 { let w = 5 + 1.5 * mouth, h = 1 + 5.5 * mouth; c.fillEllipse(in: CGRect(x: 9 - w / 2, y: 9.8, width: w, height: h)) }
            if dot {                                         // an answer waits: a dot, cut out of the ghost
                c.setBlendMode(.clear); c.fillEllipse(in: CGRect(x: 10.5, y: -0.5, width: 8, height: 8))
                c.setBlendMode(.normal); c.fillEllipse(in: CGRect(x: 12, y: 1, width: 5, height: 5))
            }
            return true
        }
        i.isTemplate = true
        i.accessibilityDescription = "Ghost AI"
        return i
    }

    /// The app's icon at a size in pixels.
    @MainActor static func icon(_ n: Int) -> NSBitmapImageRep? {
        let r = ImageRenderer(content: IconView().frame(width: 1024, height: 1024))
        r.scale = CGFloat(n) / 1024
        return r.cgImage.map { NSBitmapImageRep(cgImage: $0) }
    }
    /// For build.sh: every size `iconutil` wants.
    @MainActor static func writeIcons(_ dir: String) -> Bool {
        for s in [16, 32, 128, 256, 512] {
            for x in [1, 2] {
                guard let d = icon(s * x)?.representation(using: .png, properties: [:]),
                      (try? d.write(to: URL(fileURLWithPath: "\(dir)/icon_\(s)x\(s)\(x == 2 ? "@2x" : "").png"))) != nil else { return false }
            }
        }
        return true
    }
}

struct IconView: View {
    var body: some View {
        let g = CGRect(x: 0, y: 0, width: 600, height: 600)
        ZStack {
            RoundedRectangle(cornerRadius: 185, style: .continuous)
                .fill(LinearGradient(colors: [Color(red: 0.55, green: 0.43, blue: 0.95), Color(red: 0.17, green: 0.11, blue: 0.38)], startPoint: .top, endPoint: .bottom))
                .frame(width: 824, height: 824)
                .shadow(color: .black.opacity(0.3), radius: 12, y: 10)
            ZStack {
                Ghost().fill(LinearGradient(colors: [.white, Color(red: 0.80, green: 0.78, blue: 0.97)], startPoint: .top, endPoint: .bottom))
                    .shadow(color: .black.opacity(0.35), radius: 26, y: 18)
                Ghost.face(g, small: false).fill(Color(red: 0.13, green: 0.09, blue: 0.30))
            }.frame(width: 600, height: 600)
        }
    }
}

/// The ghost beside the title.
struct Badge: View {
    var body: some View {
        ZStack {
            Ghost().fill(.white)
            Ghost.face(CGRect(x: 0, y: 0, width: 19, height: 19), small: false).fill(Look.accent)
        }
        .frame(width: 19, height: 19).padding(5)
        .background(Circle().fill(Look.accent.gradient))
        .accessibilityHidden(true)
    }
}

extension View {
    /// Glass where the system has it, as a layer behind: text placed on glass is recoloured by what lies under the
    /// window, and black on our dark tint cannot be read. The tint keeps it readable over anything.
    func panelSurface() -> some View {
        let shape = RoundedRectangle(cornerRadius: 24, style: .continuous)
        return background {
            ZStack {
                if #available(macOS 26.0, *) { Color.clear.glassEffect(.regular, in: shape) } else { shape.fill(.regularMaterial) }
                shape.fill(Color(nsColor: .windowBackgroundColor).opacity(0.72))
                shape.strokeBorder(Color.primary.opacity(0.12))
            }
        }.clipShape(shape)
    }
}

struct RoundButton: ButtonStyle {
    var filled = false
    func makeBody(configuration c: Configuration) -> some View {
        c.label.font(.system(size: 12, weight: .semibold)).frame(width: 28, height: 28)
            .foregroundStyle(filled ? Color.white : Color.secondary)
            .background(Circle().fill(filled ? AnyShapeStyle(Look.accent.gradient) : AnyShapeStyle(Color.primary.opacity(0.08))))
            .contentShape(Circle()).opacity(c.isPressed ? 0.6 : 1)
    }
}

/// A question asked with one click.
struct QuickButton: ButtonStyle {
    @Environment(\.isEnabled) private var on
    func makeBody(configuration c: Configuration) -> some View {
        c.label.font(.system(size: 11, weight: .medium)).foregroundStyle(.primary).padding(.horizontal, 11).frame(height: 26)
            .background(Capsule().fill(Look.accent.opacity(0.3))).overlay(Capsule().strokeBorder(Look.accent.opacity(0.7)))
            .contentShape(Capsule()).opacity(!on ? 0.4 : c.isPressed ? 0.6 : 1)
    }
}

struct Chip: ToggleStyle {
    let symbol: String
    func makeBody(configuration c: Configuration) -> some View {
        Button { c.isOn.toggle() } label: {
            HStack(spacing: 5) { Image(systemName: symbol).font(.system(size: 10, weight: .semibold)); c.label.font(.system(size: 11, weight: .medium)) }
                .foregroundStyle(c.isOn ? Color.primary : Color.secondary)
                .padding(.horizontal, 10).frame(height: 24)
                .background(Capsule().fill(c.isOn ? Look.accent.opacity(0.35) : Color.primary.opacity(0.06)))
                .overlay(Capsule().strokeBorder(c.isOn ? Look.accent : Color.primary.opacity(0.1)))
                .contentShape(Capsule())
        }.buttonStyle(.plain).accessibilityAddTraits(c.isOn ? [.isToggle, .isSelected] : .isToggle)
    }
}
