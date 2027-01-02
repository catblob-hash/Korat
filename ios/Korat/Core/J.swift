import Foundation

/// A piece of JSON as the core tells it: read by name, with nothing where there is nothing.
@dynamicMemberLookup
nonisolated struct J: @unchecked Sendable {
    let raw: Any?

    init(_ raw: Any?) { self.raw = raw is NSNull ? nil : raw }

    static let none = J(nil)

    static func parse(_ data: Data) -> J { J(try? JSONSerialization.jsonObject(with: data, options: [.fragmentsAllowed])) }

    subscript(dynamicMember key: String) -> J { self[key] }
    subscript(key: String) -> J { J((raw as? [String: Any])?[key]) }
    subscript(i: Int) -> J {
        guard let a = raw as? [Any], a.indices.contains(i) else { return .none }
        return J(a[i])
    }

    var exists: Bool { raw != nil }
    var string: String? { raw as? String }
    var text: String { string ?? "" }
    var number: Double? { (raw as? NSNumber)?.doubleValue }
    var int: Int { (raw as? NSNumber)?.intValue ?? 0 }
    /// An id of the core's. (None of these is called as something the core tells: a name read off this is the core's.)
    var u64: UInt64 { (raw as? NSNumber)?.uint64Value ?? 0 }
    var yes: Bool { (raw as? NSNumber)?.boolValue ?? false }
    var list: [J] { (raw as? [Any])?.map { J($0) } ?? [] }
    var strings: [String] { list.compactMap(\.string) }
    var names: [String] { (raw as? [String: Any])?.keys.sorted() ?? [] }
    var url: URL? { string.map { URL(filePath: $0) } }
}

nonisolated extension J: Equatable {
    static func == (a: J, b: J) -> Bool {
        switch (a.raw, b.raw) {
        case (nil, nil): true
        case let (x?, y?): (x as AnyObject).isEqual(y)
        default: false
        }
    }
}
