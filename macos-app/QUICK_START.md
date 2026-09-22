# Quick Start Guide - Creating the macOS App

Follow these steps to create the Engineer Assistant macOS app.

## Step 1: Open Xcode

```bash
# Open Xcode from Applications or run:
open -a Xcode
```

## Step 2: Create New Project

1. In Xcode, select **File > New > Project** (or press ⇧⌘N)
2. Select **macOS** tab at the top
3. Choose **App** template
4. Click **Next**

## Step 3: Configure Project

Fill in the project details:

- **Product Name**: `EngineerAssistant`
- **Team**: Leave as "None" for now (or select your team)
- **Organization Identifier**: `com.yourname` (e.g., `com.gioelemo`)
- **Bundle Identifier**: Will auto-populate as `com.yourname.EngineerAssistant`
- **Interface**: Select **SwiftUI**
- **Language**: **Swift**
- **Use Core Data**: Leave **unchecked**
- **Include Tests**: Leave **checked** (optional)

Click **Next**

## Step 4: Choose Location

1. Navigate to: `/Users/gioelemolinari/Desktop/engineer-assistant/macos-app/`
2. **UNCHECK** "Create Git repository" (we already have one)
3. Click **Create**

## Step 5: Delete Default Files

Xcode creates some default files we don't need:

1. In the Project Navigator (left sidebar), find and delete:
   - `EngineerAssistantApp.swift` (select and press Delete, then "Move to Trash")
   - `ContentView.swift` (we'll use menu bar app, not a window)

## Step 6: Add Our Files

1. Right-click on **EngineerAssistant** folder in Project Navigator
2. Select **Add Files to "EngineerAssistant"...**
3. Navigate to `/Users/gioelemolinari/Desktop/engineer-assistant/macos-app/`
4. Select these files (hold ⌘ to select multiple):
   - `AppDelegate.swift`
   - `DockerManager.swift`
5. Make sure **"Copy items if needed"** is checked
6. Click **Add**

## Step 7: Update Info.plist

The `LSUIElement` key makes this a menu bar app (no dock icon):

1. In Project Navigator, select **Info.plist**
2. Right-click in the editor area and choose **Open As > Source Code**
3. Replace contents with the `Info.plist` from this directory

Or manually:
1. Click **+** button to add a new key
2. Type: `Application is agent (UIElement)`
3. Set Type to **Boolean**
4. Set Value to **YES**

## Step 8: Configure Signing & Capabilities

1. Select the **EngineerAssistant** project (blue icon at top of navigator)
2. Select the **EngineerAssistant** target
3. Go to **Signing & Capabilities** tab

### Disable App Sandbox

The app needs to run Docker commands, which requires disabling the sandbox:

1. Find **App Sandbox** capability
2. Click the **trash icon** to remove it
   - Or hover over it and click the **X** that appears

### Add Hardened Runtime (Optional, for distribution)

1. Click **+ Capability**
2. Search for "Hardened Runtime"
3. Double-click to add it

## Step 9: Add docker-compose.mcp.yml as Resource

1. In Project Navigator, right-click **EngineerAssistant** folder
2. Select **Add Files to "EngineerAssistant"...**
3. Navigate to `/Users/gioelemolinari/Desktop/engineer-assistant/`
4. Select `docker-compose.mcp.yml`
5. **CHECK** "Copy items if needed"
6. Click **Add**

### Verify it's in Bundle Resources:

1. Select **EngineerAssistant** project
2. Select **EngineerAssistant** target
3. Go to **Build Phases** tab
4. Expand **Copy Bundle Resources**
5. Verify `docker-compose.mcp.yml` is listed
   - If not, click **+** and add it

## Step 10: Build and Run

1. Make sure the scheme is set to **EngineerAssistant** (top left, next to play button)
2. Click the **Play** button (▶) or press **⌘R**
3. The app should compile and run

### First Run

- You should see a **gear icon** (⚙️) appear in your menu bar
- Click it to see the menu with options:
  - Start Services
  - Stop Services
  - Restart Services
  - Open Dashboard
  - View Logs
  - About
  - Quit

## Step 11: Test It

1. Click **Start Services**
2. If Docker isn't running, it will prompt you to start Docker Desktop
3. Wait for services to start (you'll see a notification)
4. The Dashboard should open automatically in your browser
5. Visit http://localhost:8501 to verify

## Troubleshooting

### "docker-compose: command not found"

Docker isn't in the PATH. Fix:

```bash
# Create symlink (if using Docker Desktop)
sudo ln -sf /Applications/Docker.app/Contents/Resources/bin/docker-compose /usr/local/bin/docker-compose
```

### "Build Failed" Errors

1. Check you're using Swift 5.5+ (Xcode 14+)
2. Make sure macOS deployment target is 12.0+ (in Build Settings)
3. Clean build folder: **Product > Clean Build Folder** (⇧⌘K)

### Menu Bar Icon Doesn't Appear

1. Check Info.plist has `LSUIElement` = `YES`
2. Try restarting Xcode
3. Make sure app is running (check Activity Monitor)

### Can't Find docker-compose.mcp.yml

The DockerManager looks in:
1. Bundle resources (if you added it to the project)
2. Parent directory of the app bundle

For development, option 2 works. For distribution, use option 1.

## Next Steps

### Customize the Icon

1. Create or find an icon (1024x1024 PNG)
2. Use [Icon Set Creator](https://apps.apple.com/app/icon-set-creator/id939343785) to create .icns
3. Add to **Assets.xcassets > AppIcon**
4. Update AppDelegate.swift to use: `button.image = NSImage(named: "AppIcon")`

### Add More Features

- Service status monitoring (see ServiceMonitor.swift template in README)
- SwiftUI dashboard window
- Log viewer in-app
- Configuration UI

### Build for Distribution

1. **Product > Archive**
2. **Distribute App > Copy App**
3. Test the exported .app
4. Create DMG with `create-dmg` (see main README)

## Resources

- [Swift Documentation](https://swift.org/documentation/)
- [Xcode Help](https://developer.apple.com/documentation/xcode)
- [NSStatusBar](https://developer.apple.com/documentation/appkit/nsstatusbar)
- [Process/Task](https://developer.apple.com/documentation/foundation/process)

---

**Need help?** Check the main README.md or the comments in the Swift files.
