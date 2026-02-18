from PySide6.QtWidgets import (
    QApplication, QWidget, QVBoxLayout, QHBoxLayout, QPushButton, QStackedWidget
)
from Lorenz_OOP_cores import MainWindowLorenz
from Rossler_OOP_cores import MainWindowRossler
from Chua_OOP_cores import MainWindowChua
from doisd_cores import PhasePortraitApp
import sys

# Placeholder for the 2D Plot widget
"""
class Custom2DPlotWidget(QWidget):
    def __init__(self):
        super().__init__()
        layout = QVBoxLayout()
        self.setLayout(layout)
        label = QLabel("2D Plot Placeholder")
        layout.addWidget(label)
"""


# MainWindow class with dynamic plotting
class MainWindow(QWidget):
    def __init__(self):
        super().__init__()

        self.setWindowTitle("Dino.py")
        self.resize(1200, 800)

        # Create a vertical layout for the entire window
        main_layout = QVBoxLayout(self)

        # Top buttons for switching between 2D/3D plots
        button_layout = QHBoxLayout()
        btn_2d_plot = QPushButton('2D Plot')
        btn_lorenz = QPushButton('Lorenz 3D Plot')
        btn_rossler = QPushButton('Rossler 3D Plot')
        btn_chua = QPushButton('Chua 3D Plot')

        button_layout.addWidget(btn_2d_plot)
        button_layout.addWidget(btn_lorenz)
        button_layout.addWidget(btn_rossler)
        button_layout.addWidget(btn_chua)

        # Add the button layout to the main layout
        main_layout.addLayout(button_layout)

        # Stack widget to display different plots (2D, Lorenz, Rossler, Chua)
        self.stack = QStackedWidget()
        self.phase_portrait_app = PhasePortraitApp()  # Instance of 2D Plot
        self.lorenz_plot = MainWindowLorenz()  # Instance of Lorenz plot
        self.lorenz_plot.clean_plot()
        self.rossler_plot = MainWindowRossler()  # Instance of Rossler plot
        self.rossler_plot.clean_plot()
        self.chua_plot = MainWindowChua()  # Instance of Chua plot
        self.chua_plot.clean_plot()

        self.lista = []
        # Add initial widgets to the stack
        self.stack.addWidget(self.phase_portrait_app)
        self.lista.append(self.phase_portrait_app)
        self.stack.addWidget(self.lorenz_plot)
        self.lista.append(self.lorenz_plot)
        self.stack.addWidget(self.rossler_plot)
        self.lista.append(self.rossler_plot)
        self.stack.addWidget(self.chua_plot)
        self.lista.append(self.chua_plot)

        # Add the stacked widget to the main layout
        main_layout.addWidget(self.stack)

        # Connect buttons to change the stack widget index
        """
        btn_2d_plot.clicked.connect(lambda: self.stack.setCurrentIndex(0))
        btn_lorenz.clicked.connect(lambda: self.stack.setCurrentIndex(1))
        btn_rossler.clicked.connect(lambda: self.stack.setCurrentIndex(2))
        btn_chua.clicked.connect(lambda: self.stack.setCurrentIndex(3))
        """

        btn_2d_plot.clicked.connect(self.update_graph_2d)
        btn_lorenz.clicked.connect(self.update_graph_lorenz)
        btn_rossler.clicked.connect(self.update_graph_rossler)
        btn_chua.clicked.connect(self.update_graph_chua)

    # Function to update the Lorenz attractor graph
    def update_graph_2d(self):
        for widget in self.lista:
            widget.clean_plot()
        new_plot = PhasePortraitApp()  # Create a new 2D plot
        self.stack.insertWidget(0, new_plot)  # Add the new widget at index 0
        self.stack.setCurrentIndex(0)  # Switch to the new widget
        # self.phase_portrait_app = new_plot  # Update reference
        self.lista[0] = new_plot

    def update_graph_lorenz(self):
        for widget in self.lista:
            widget.clean_plot()
        new_plot = MainWindowLorenz()  # Create a new 2D plot
        self.stack.insertWidget(1, new_plot)  # Add the new widget at index 0
        self.stack.setCurrentIndex(1)  # Switch to the new widget
        # self.phase_portrait_app = new_plot  # Update reference
        self.lista[1] = new_plot

    # Function to update the Rossler attractor graph
    def update_graph_rossler(self):
        for widget in self.lista:
            widget.clean_plot()
        new_plot = MainWindowRossler()  # Create a new 2D plot
        self.stack.insertWidget(2, new_plot)  # Add the new widget at index 0
        self.stack.setCurrentIndex(2)  # Switch to the new widget
        # self.phase_portrait_app = new_plot  # Update reference
        self.lista[2] = new_plot

    # Function to update the Chua attractor graph
    def update_graph_chua(self):
        for widget in self.lista:
            widget.clean_plot()
        new_plot = MainWindowChua()  # Create a new 2D plot
        self.stack.insertWidget(3, new_plot)  # Add the new widget at index 0
        self.stack.setCurrentIndex(3)  # Switch to the new widget
        # self.phase_portrait_app = new_plot  # Update reference
        self.lista[3] = new_plot


# Entry point for the application
if __name__ == "__main__":
    app = QApplication(sys.argv)
    window = MainWindow()
    window.show()
    sys.exit(app.exec())

