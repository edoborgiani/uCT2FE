# PyInstaller spec: builds dist/uCT2FE/ with two executables sharing one runtime:
#   uCT2FE.exe      - windowed GUI
#   uCT2FE-cli.exe  - console version (uCT2FE-cli run config.json)
# Build with:  pyinstaller packaging/uct2fe.spec --noconfirm   (see build_exe.ps1)

from PyInstaller.utils.hooks import collect_all

datas, binaries, hiddenimports = [], [], []
for pkg in ("meshlib", "meshpy", "nrrd"):
    d, b, h = collect_all(pkg)
    datas += d
    binaries += b
    hiddenimports += h
datas += [("../src/uct2fe/templates", "templates")]

# vtk/pyvista/SimpleITK are no longer used by the app (pyvista is a test-only dependency).
excludes = ["matplotlib", "IPython", "jupyter", "notebook", "pytest", "PyQt5", "PySide6",
            "vtk", "vtkmodules", "pyvista", "SimpleITK", "PIL"]


def analysis(script):
    return Analysis(
        [script],
        pathex=["../src"],
        binaries=binaries,
        datas=datas,
        hiddenimports=hiddenimports,
        excludes=excludes,
        noarchive=False,
    )


a_gui = analysis("launch_gui.py")
a_cli = analysis("launch_cli.py")

exe_gui = EXE(
    PYZ(a_gui.pure), a_gui.scripts, [], exclude_binaries=True,
    name="uCT2FE", console=False, upx=False,
)
exe_cli = EXE(
    PYZ(a_cli.pure), a_cli.scripts, [], exclude_binaries=True,
    name="uCT2FE-cli", console=True, upx=False,
)

coll = COLLECT(
    exe_gui, a_gui.binaries, a_gui.datas,
    exe_cli, a_cli.binaries, a_cli.datas,
    name="uCT2FE", upx=False,
)
