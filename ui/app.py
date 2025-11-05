from __future__ import annotations
import sys
from PyQt6 import QtWidgets
from .main_window import MainWindow

def main():
    app = QtWidgets.QApplication(sys.argv)
    win = MainWindow(); win.show()
    sys.exit(app.exec())


if __name__ == "__main__":
    main()


if __name__ == '__main__':
    main()
