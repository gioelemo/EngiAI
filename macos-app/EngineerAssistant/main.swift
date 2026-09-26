//
//  main.swift
//  EngiAI
//
//  Explicit main entry point to ensure app launches properly
//

import Cocoa

print("🎬 Main.swift executing - app is starting")

// NSApplication.delegate is a weak reference, so the delegate has to be owned by
// something that outlives the run loop.
let appDelegate = AppDelegate()

// AppDelegate's conformance to NSApplicationDelegate is main-actor isolated, which
// top-level code cannot use directly. Assuming isolation here gives the compiler the
// context it needs instead of leaving a Swift 6 error in waiting.
MainActor.assumeIsolated {
    let app = NSApplication.shared
    app.delegate = appDelegate

    print("🎬 App delegate set, starting run loop")
    app.run()
}
