// swift-tools-version: 6.2
import PackageDescription

let package = Package(
    name: "DeFormer",
    platforms: [.macOS(.v15)],
    products: [
        // A song in, twelve instrument families out: Meta's DeFormer
        // on the GPU. The weights are fetched separately.
        .library(name: "DeFormer", targets: ["DeFormer"]),
    ],
    dependencies: [
        .package(url: "https://github.com/ml-explore/mlx-swift.git", .upToNextMajor(from: "0.32.3")),
    ],
    targets: [
        // Minutes of GPU work behind `async` calls: the nonsending default
        // stays off, or the work would run on a main-actor caller's thread.
        .target(name: "DeFormer", dependencies: [.product(name: "MLX", package: "mlx-swift")]),
        .testTarget(name: "DeFormerTests",
                    dependencies: ["DeFormer", .product(name: "MLX", package: "mlx-swift")]),
    ]
)

// Swift 7's import rule, today: a file must import every module whose members
// it uses, rather than leaning on another file's imports.
for target in package.targets where target.type != .system && target.type != .binary && target.type != .plugin {
    target.swiftSettings = (target.swiftSettings ?? []) + [.enableUpcomingFeature("MemberImportVisibility")]
}
