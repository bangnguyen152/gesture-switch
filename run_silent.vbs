Set WshShell = CreateObject("WScript.Shell")
Set FSO = CreateObject("Scripting.FileSystemObject")
Dir = FSO.GetParentFolderName(WScript.ScriptFullName)
WshShell.CurrentDirectory = Dir
PythonW = Dir & "\.venv\Scripts\pythonw.exe"
If FSO.FileExists(PythonW) Then
    WshShell.Run """" & PythonW & """ -m gesture_switch.main --minimized", 0, False
Else
    WshShell.Run "uv run --no-sync gesture-switch --minimized", 0, False
End If
