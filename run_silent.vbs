Set WshShell = CreateObject("WScript.Shell")
Set FSO = CreateObject("Scripting.FileSystemObject")
Dir = FSO.GetParentFolderName(WScript.ScriptFullName)
WshShell.CurrentDirectory = Dir
WshShell.Run "uv run --no-sync gesture-switch --minimized", 0, False
