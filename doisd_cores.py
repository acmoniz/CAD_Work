import sys
from PySide6.QtWidgets import (
    QApplication, QWidget, QVBoxLayout, QHBoxLayout, QLabel, QLineEdit,
    QPushButton, QErrorMessage, QFrame, QCheckBox
)
from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg as FigureCanvas
import numpy as np
import matplotlib.pyplot as plt
from scipy.integrate import solve_ivp
from math import sin, cos, tan, exp
import warnings
import time
from scipy.interpolate import splrep
from PySide6.QtCore import Slot

# Add this line to raise warnings as errors
warnings.filterwarnings("error")

spl_download = 0

# Utility functions for safely evaluating user input and solving the system
def safe_eval(expr, variables):
    expr = expr.replace('^', '**')

    updated_expr = ""
    i = 0
    while i < len(expr):
        if i < len(expr) - 2 and expr[i:i + 3] == '**-':
            updated_expr += '**(-'
            i += 3
            while i < len(expr) and (expr[i].isdigit() or expr[i] == '.'):
                updated_expr += expr[i]
                i += 1
            updated_expr += ')'
        else:
            updated_expr += expr[i]
            i += 1

    allowed_functions = {
        'sin': sin,
        'cos': cos,
        'tan': tan,
        'log': np.log10,  # log10
        'ln': np.log,  # natural log
        'exp': exp,
        'sqrt': np.sqrt,  # square root
        'x': variables[0],
        'y': variables[1],
    }

    return eval(updated_expr, {"__builtins__": None}, allowed_functions)


def custom_system(t, z, eq1, eq2):
    x, y = z
    dxdt = safe_eval(eq1, [x, y])
    dydt = safe_eval(eq2, [x, y])
    return [dxdt, dydt]


# Event function that checks if time has exceeded a threshold
def time_event(start_time, time_limit_ms):
    elapsed_time = (time.time() - start_time) * 1000  # Convert to milliseconds
    return time_limit_ms - elapsed_time  # Stop when this goes negative


time_event.terminal = True  # Stop the solver if the event is triggered
time_event.direction = -1  # Only trigger when going below zero


# Solve the system with a time limit (3000ms)
def solve_system_with_time_limit(eq1, eq2, t_span, x0, y0, file_name, time_limit_ms=3000, cp=100, p=3):
    start_time = time.time()  # Track when the solver starts

    # Define the event function with the extra arguments needed
    def event_function(x, y, z, w):
        return time_event(start_time, time_limit_ms)

    trajectory = solve_ivp(custom_system, (0, t_span), [x0, y0], t_eval=np.linspace(0, t_span, 1000),
                           args=(eq1, eq2), events=event_function)

    global spl_download

    if spl_download:
        trajectory_spl = solve_ivp(custom_system, (0,t_span), [x0, y0], t_eval=np.linspace(0, t_span, cp),
                               args=(eq1, eq2), events=event_function)

        x_points = trajectory_spl.y[0]
        y_points = trajectory_spl.y[1]

        # Fit the spline for x and y separately
        t_x, c_x, k_x = splrep(np.linspace(0, 1, len(x_points)), x_points, k=p)
        t_y, c_y, k_y = splrep(np.linspace(0, 1, len(y_points)), y_points, k=p)

        if file_name[-4:] == '.txt':
            file_name = file_name[:-4]

        with open(f"{file_name}_knot.txt", 'w') as file:
            for t1, t2 in zip(t_x, t_y):
                file.write(f'{t1}\n')

        with open(f"{file_name}_cont_p.txt", 'w') as file:
            for i in range(0, len(c_x)-int(p)-1):
                file.write(f'{c_x[i]}   {c_y[i]}\n')

    return trajectory  # Return the valid trajectory if successful


# Plotting functions
def plot_phase_portrait(left_bound, right_bound, lower_bound, upper_bound, eq1=None, eq2=None, show_vectors=True):
    fig, ax = plt.subplots(figsize=(8, 6))
    ax.set_xlim(left_bound, right_bound)
    ax.set_ylim(lower_bound, upper_bound)
    ax.axhline(0, color='k', lw=0.5, ls='--')
    ax.axvline(0, color='k', lw=0.5, ls='--')
    ax.set_xlabel('x')
    ax.set_ylabel('y')
    ax.grid(True)
    ax.set_aspect('equal', adjustable='box')

    if show_vectors and eq1 and eq2:
        x_vals = np.linspace(left_bound, right_bound, 20)
        y_vals = np.linspace(lower_bound, upper_bound, 20)

        X, Y = np.meshgrid(x_vals, y_vals)
        DX = np.zeros(X.shape)
        DY = np.zeros(Y.shape)
        magnitudes = np.zeros(X.shape)
        min_mag = float('inf')

        for i in range(len(x_vals)):
            for j in range(len(y_vals)):
                try:
                    dxdt, dydt = custom_system(0, [X[i, j], Y[i, j]], eq1, eq2)
                    magnitude = np.sqrt(dxdt ** 2 + dydt ** 2)
                    magnitudes[i, j] = magnitude

                    if magnitude > 0:
                        DX[i, j] = dxdt / magnitude
                        DY[i, j] = dydt / magnitude
                        min_mag = min(magnitude, min_mag)
                    else:
                        DX[i, j] = 0
                        DY[i, j] = 0
                except (Exception, RuntimeWarning, RuntimeError):
                    DX[i, j] = 0
                    DY[i, j] = 0
                    magnitudes[i, j] = 0

        norm_vectors = plt.Normalize(min_mag, magnitudes.max())
        cmap_vectors = plt.cm.viridis
        quiver = ax.quiver(X, Y, DX, DY, magnitudes, cmap=cmap_vectors, norm=norm_vectors, angles='xy')
        fig.colorbar(quiver, ax=ax, orientation='vertical', fraction=0.046, pad=0.04).set_label('Vector Magnitude')

    return fig


def plot_phase_portrait_with_trajectory(left_bound, right_bound, lower_bound, upper_bound, eq1, eq2, t_span, x0, y0, file_name, cp, p):
    fig = plot_phase_portrait(left_bound, right_bound, lower_bound, upper_bound, eq1, eq2)
    ax = fig.axes[0]

    # Solve the system with the time limit (3000ms)
    trajectory = solve_system_with_time_limit(eq1, eq2, t_span, x0, y0, file_name,3000, cp=cp, p=p)

    ax.plot(trajectory.y[0], trajectory.y[1], lw=2)

    return fig



class PhasePortraitApp(QWidget):
    def __init__(self):

        """# Classes importadas dentro da classe para evitar imports circulares
        from Lorenz_OOP_cores import LorenzCanvas
        from Rossler_OOP_cores import RosslerCanvas
        from Chua_OOP_cores import ChuaCanvas"""


        super().__init__()

        self.plot_line_visible = False  # Initialize as False (hide plot line by default)
        self.initUI()
        self.clean_plot()  # Show the empty grid at startup

    def initUI(self):
        self.setWindowTitle("Custom System Phase Portrait")

        # Main layout
        main_layout = QHBoxLayout(self)

        # Plot frame (right side)
        self.plot_frame = QFrame(self)
        self.plot_layout = QVBoxLayout(self.plot_frame)
        self.plot_frame.setLayout(self.plot_layout)
        self.plot_frame.setStyleSheet("background-color: lightblue;")
        main_layout.addWidget(self.plot_frame)

        # Input frame (left side)
        input_frame = QFrame(self)
        input_frame.setStyleSheet("background-color: darkblue;")
        input_layout = QVBoxLayout(input_frame)
        input_frame.setLayout(input_layout)
        main_layout.addWidget(input_frame)

        # User inputs
        self.left_bound = self.create_input(input_layout, "Left Bound:", "0")
        self.right_bound = self.create_input(input_layout, "Right Bound:", "5")
        self.lower_bound = self.create_input(input_layout, "Lower Bound:", "0")
        self.upper_bound = self.create_input(input_layout, "Upper Bound:", "5")
        self.eq1 = self.create_input(input_layout, "dx/dt:", "x - x*y")
        self.eq2 = self.create_input(input_layout, "dy/dt:", "x*y - y")
        # self.t_span_start = self.create_input(input_layout, "t_span Start:", "0")
        self.t_span_end = self.create_input(input_layout, "t_span End:", "30")
        self.x0 = self.create_input(input_layout, "x0:", "4")
        self.y0 = self.create_input(input_layout, "y0:", "2")
        self.file_name = self.create_input(input_layout, "File name:", "spline.txt")
        self.cp = self.create_input(input_layout, "nº c_points:", "100")
        self.p = self.create_input(input_layout, "degree p:", "3")

        #Check box
        self.spl_check = QCheckBox()
        self.spl_status = self.spl_check.isChecked()
        self.spl_check.stateChanged.connect(self.update_spl_status)
        label = QLabel("Download .txt:")
        label.setStyleSheet("color: white;")
        input_layout.addWidget(label)
        input_layout.addWidget(self.spl_check)


        # Buttons
        self.update_button = QPushButton("Update Plot")
        self.update_button.setStyleSheet("background-color: white;")  # White button
        self.update_button.clicked.connect(self.update_plot)
        input_layout.addWidget(self.update_button)

        self.toggle_button = QPushButton("Show/Hide Trajectory")
        self.toggle_button.setStyleSheet("background-color: white;")  # White button
        self.toggle_button.clicked.connect(self.toggle_plot_line)
        input_layout.addWidget(self.toggle_button)

        self.clean_button = QPushButton("Clean Plot")
        self.clean_button.setStyleSheet("background-color: white;")  # White button
        self.clean_button.clicked.connect(self.clean_plot)
        input_layout.addWidget(self.clean_button)

    @Slot()
    def update_spl_status(self):
        # Update the custom checkbox_status attribute
        self.spl_status = self.spl_check.isChecked()

    def create_input(self, layout, label_text, default_value):
        label = QLabel(label_text)
        label.setStyleSheet("color: white;")
        layout.addWidget(label)
        input_field = QLineEdit()
        input_field.setText(default_value)
        input_field.setStyleSheet("background-color: white; color: black;")
        layout.addWidget(input_field)
        return input_field

    def clear_plot(self):
        # Remove the previous plot widget if it exists
        while self.plot_layout.count() > 0:
            item = self.plot_layout.takeAt(0)
            widget = item.widget()
            if widget is not None:
                widget.deleteLater()

    def update_plot(self):
        try:
            left_bound = float(self.left_bound.text())
            right_bound = float(self.right_bound.text())
            lower_bound = float(self.lower_bound.text())
            upper_bound = float(self.upper_bound.text())
            eq1 = self.eq1.text()
            eq2 = self.eq2.text()

            if right_bound <= left_bound or upper_bound <= lower_bound:
                raise ValueError("Right/Upper bounds must be greater than Left/Lower bounds.")

            fig = plot_phase_portrait(left_bound, right_bound, lower_bound, upper_bound, eq1, eq2)
            self.plot_line_visible = False  # Reset plot line visibility when updating

            # Clear previous plot
            self.clear_plot()

            # Display the new plot
            canvas = FigureCanvas(fig)
            canvas.draw()
            self.plot_layout.addWidget(canvas)

            # Close the figure to avoid the memory warning
            plt.close(fig)

        except Exception as e:
            self.clean_plot()  # Show the empty grid when an error occurs
            error_dialog = QErrorMessage(self)
            error_dialog.showMessage(str(e))

    def toggle_plot_line(self):
        try:
            left_bound = float(self.left_bound.text())
            right_bound = float(self.right_bound.text())
            lower_bound = float(self.lower_bound.text())
            upper_bound = float(self.upper_bound.text())
            eq1 = self.eq1.text()
            eq2 = self.eq2.text()
            #t_span_start = float(self.t_span_start.text())
            t_span_end = float(self.t_span_end.text())
            x0 = float(self.x0.text())
            y0 = float(self.y0.text())
            file_name = str(self.file_name.text())

            cp = int(self.cp.text())
            p = int(self.p.text())

            if right_bound <= left_bound or upper_bound <= lower_bound:
                raise ValueError("Right/Upper bounds must be greater than Left/Lower bounds.")

            # Toggle the plot line visibility
            if not self.plot_line_visible:

                global spl_download

                spl_download = 1 if self.spl_status == True else 0

                # Solve the system with a 3000ms time limit
                fig = plot_phase_portrait_with_trajectory(left_bound, right_bound, lower_bound, upper_bound,
                                                        eq1, eq2, t_span_end, x0, y0, file_name, cp, p)
                self.plot_line_visible = True
            else:
                fig = plot_phase_portrait(left_bound, right_bound, lower_bound, upper_bound, eq1, eq2)
                self.plot_line_visible = False

            # Clear previous plot
            self.clear_plot()

            # Display the new plot
            canvas = FigureCanvas(fig)
            canvas.draw()
            self.plot_layout.addWidget(canvas)

            # Close the figure to avoid the memory warning
            plt.close(fig)

        except Exception as e:
            self.clean_plot()  # Show the empty grid when an error occurs
            error_dialog = QErrorMessage(self)
            if str(e) != "f(a) and f(b) must have different signs":  # quando a execução demora muito, o erro
                # tem a ver com a direção de time_event.direction, daí a mensagem
                error_dialog.showMessage(str(e))
            else:
                error_dialog.showMessage("Plotting process took longer than 3000ms!!!")

    def clean_plot(self):
        # Reset the plot line visibility
        self.plot_line_visible = False

        # Display an empty grid
        fig = plot_phase_portrait(0, 5, 0, 5)
        self.clear_plot()

        canvas = FigureCanvas(fig)
        canvas.draw()
        self.plot_layout.addWidget(canvas)

        # Close the figure to avoid the memory warning
        plt.close(fig)
        print(f"Cleanup called for {self.__class__.__name__}")


if __name__ == '__main__':
    app = QApplication(sys.argv)
    window = PhasePortraitApp()
    window.show()
    sys.exit(app.exec())


