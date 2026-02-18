import sys
import numpy as np
import matplotlib
import matplotlib.pyplot as plt
from PySide6.QtWidgets import (
    QApplication, QMainWindow, QVBoxLayout, QWidget, QHBoxLayout, QLabel, QLineEdit, QPushButton, QFrame, QFormLayout,
    QSpacerItem, QSizePolicy, QCheckBox, QErrorMessage
)
from PySide6.QtCore import Slot
from matplotlib.backends.backend_qt5agg import FigureCanvasQTAgg as FigureCanvas
from matplotlib.animation import FuncAnimation
from scipy.integrate import odeint
import ezdxf
from colorsys import hsv_to_rgb
import warnings

# Add this line to raise warnings as errors
warnings.filterwarnings("error")

# Use the 'QtAgg' backend for Matplotlib
matplotlib.use('QtAgg')

dxf_download = 0


# Custom QWidget to hold the Matplotlib plot
class RosslerCanvas(FigureCanvas):
    speed_coef = 5
    def __init__(self, parent=None):
        self.fig = plt.figure()
        self.ax = self.fig.add_subplot(111, projection='3d')
        super().__init__(self.fig)
        self.setParent(parent)
        self.trajectory = []
        self.num_points = 50000
        self.speed_factor = 10  # Default speed factor
        self.ani = None  # Animation object
        self.zoom_factor = 1.1  # Zoom factor

    def clean_plot_rossler(self):
        if self.ani:
            self.ani.event_source.stop()
        self.ax.clear()
        self.ax.grid(False)
        self.ax.set_xticks([])
        self.ax.set_yticks([])
        self.ax.set_zticks([])
        self.ax.set_xlabel('')
        self.ax.set_ylabel('')
        self.ax.set_zlabel('')
        self.ax.set_title('')
        self.draw()

    def rossler(self, state, t, a, b, c):
        x, y, z = state
        dxdt = -y - z
        dydt = x + a * y
        dzdt = b + z * (x - c)
        return np.array([dxdt ,dydt ,dzdt])

    def solve_rossler(self, initial_state, a, b, c, file_name, num_points=50000, t_span = 1000):
        t = np.linspace(0, t_span, num_points)

        states = odeint(self.rossler, initial_state, t, args=(a, b, c))

        def vector_magnitude(vector):
            return np.sqrt(sum(v ** 2 for v in vector))

        magnitudes = [vector_magnitude(self.rossler(i, 0, a, b, c)) for i in states]

        min_magnitude = min(magnitudes)
        max_magnitude = max(magnitudes)
        norm_magnitudes = [(m - min_magnitude) / (max_magnitude - min_magnitude) for m in magnitudes]

        def hue_to_truecolor(hue, saturation=1.0, value=0.85):
            """
            Converts an HSV color to a TrueColor value.
            Hue is mapped between 0 (red) and 70 (yellowish-green).
            """
            r, g, b = hsv_to_rgb(hue / 360, saturation, value)  # Convert hue to RGB
            R = int(r * 255)
            G = int(g * 255)
            B = int(b * 255)
            return (R << 16) + (G << 8) + B

        def truecolor_from_magnitude(magnitude):
            """
            Maps a normalized magnitude (0 to 1) to a TrueColor value.
            Hue transitions from 0 (red) to 70 (yellowish-green).
            """
            hue = 70 * magnitude  # Linearly interpolate the hue
            return hue_to_truecolor(hue)

        global dxf_download

        if dxf_download:
            # Create a new DXF document using ezdxf
            doc = ezdxf.new()
            msp = doc.modelspace()

            # Variables to track the extents of the drawing
            min_x, min_y = float('inf'), float('inf')
            max_x, max_y = float('-inf'), float('-inf')

            # Iterate through line segments
            for i in range(len(states) - 1):
                x1, y1, z1 = states[i]
                x2, y2, z2 = states[i + 1]

                # Map magnitude directly to a TrueColor value
                magnitude = norm_magnitudes[i]
                truecolor = truecolor_from_magnitude(magnitude)  # Custom function for color mapping

                # Update the extents
                min_x = min(min_x, x1, x2)
                min_y = min(min_y, y1, y2)
                max_x = max(max_x, x1, x2)
                max_y = max(max_y, y1, y2)

                # Add a line entity with TrueColor
                line = msp.add_line((x1, y1, z1), (x2, y2, z2))
                line.dxf.color = 0  # Set to ByLayer to allow TrueColor
                line.rgb = (truecolor >> 16 & 255, truecolor >> 8 & 255, truecolor & 255)

            # Calculate the center and size of the bounding box
            center_x = (min_x + max_x) / 2
            center_y = (min_y + max_y) / 2
            width = max_x - min_x
            height = max_y - min_y

            # Create a new named view in the VIEW table to adjust the modelspace view
            view_name = "CenteredView"
            view_table = doc.views
            view = view_table.new(name=view_name)

            # Set the view center and scale
            view.dxf.center = (center_x, center_y)
            view.dxf.height = max(width, height) * 1.1  # Add a margin of 10%

            # Activate the new view in the modelspace
            doc.set_modelspace_vport(height=view.dxf.height, center=(center_x, center_y))

            # Save the DXF file
            if file_name[-4:] != '.dxf':
                file_name += '.dxf'
            doc.saveas(f'rossler_{file_name}')
            print("DXF file created successfully.")

        return states

    def plot_rossler(self, a, b, c, file_name, speed_factor=10):
        if self.ani:
            self.ani.event_source.stop()
        self.ax.clear()

        initial_state = [0.1, 0.1, 0.1]
        self.trajectory = self.solve_rossler(initial_state, a, b, c, file_name, num_points=self.num_points)

        # Set axis limits and labels
        self.ax.set_xlim([-25, 25])
        self.ax.set_ylim([-25, 25])
        self.ax.set_zlim([-5, 5])
        self.ax.set_title('Rössler Attractor', pad=30)  # Raised title
        self.ax.set_xlabel('X')
        self.ax.set_ylabel('Y')
        self.ax.set_zlabel('Z')

        # Remove the grid
        self.ax.grid(False)

        # Add LaTeX style equations with adjusted positioning
        self.ax.text2D(-0.35, 1.05, r"$\frac{dx}{dt} = -y - z$", fontsize=12, transform=self.ax.transAxes)
        self.ax.text2D(-0.35, 0.95, r"$\frac{dy}{dt} = x + ay$", fontsize=12, transform=self.ax.transAxes)
        self.ax.text2D(-0.35, 0.85, r"$\frac{dz}{dt} = b + z(x - c)$", fontsize=12, transform=self.ax.transAxes)

        # Initialize the line that will be animated
        self.line, = self.ax.plot([], [], [], lw=0.8)

        # Initialize animation with a dynamic speed factor
        self.speed_factor = speed_factor * RosslerCanvas.speed_coef
        self.ani = FuncAnimation(self.fig, self.update_animation, frames=range(0, self.num_points, self.speed_factor),
                                 interval=1, blit=False)

        # Set the view angle
        self.ax.view_init(elev=30, azim=135)
        self.draw()  # Update the plot
        print('Rossler is running')
        print('-'*20)

    def update_animation(self, i):
        x_data = self.trajectory[:i, 0]
        y_data = self.trajectory[:i, 1]
        z_data = self.trajectory[:i, 2]
        self.line.set_data(x_data, y_data)
        self.line.set_3d_properties(z_data)
        return self.line,

    def zoom_in(self):
        self.ax.set_xlim(self.ax.get_xlim()[0] / self.zoom_factor, self.ax.get_xlim()[1] / self.zoom_factor)
        self.ax.set_ylim(self.ax.get_ylim()[0] / self.zoom_factor, self.ax.get_ylim()[1] / self.zoom_factor)
        self.ax.set_zlim(self.ax.get_zlim()[0] / self.zoom_factor, self.ax.get_zlim()[1] / self.zoom_factor)
        self.draw()  # Redraw the canvas

    def zoom_out(self):
        self.ax.set_xlim(self.ax.get_xlim()[0] * self.zoom_factor, self.ax.get_xlim()[1] * self.zoom_factor)
        self.ax.set_ylim(self.ax.get_ylim()[0] * self.zoom_factor, self.ax.get_ylim()[1] * self.zoom_factor)
        self.ax.set_zlim(self.ax.get_zlim()[0] * self.zoom_factor, self.ax.get_zlim()[1] * self.zoom_factor)
        self.draw()  # Redraw the canvas


# Main Window with input fields and plot
class MainWindowRossler(QMainWindow, QWidget):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("Rössler Attractor")

        # Main widget layout
        main_layout = QHBoxLayout()
        container = QWidget()
        container.setLayout(main_layout)
        self.setCentralWidget(container)

        # Rössler Canvas on the left
        plot_frame = QFrame(self)
        plot_layout = QVBoxLayout(plot_frame)
        plot_frame.setLayout(plot_layout)

        self.rossler_canvas = RosslerCanvas(self)
        plot_layout.addWidget(self.rossler_canvas)
        main_layout.addWidget(plot_frame, 4)

        # Input fields on the right
        input_frame = QFrame(self)
        input_frame.setStyleSheet("background-color: darkblue; color: white")
        input_layout = QVBoxLayout(input_frame)
        input_layout.setContentsMargins(10, 10, 10, 10)
        main_layout.addWidget(input_frame, 1)

        # Form layout for label/input pairs
        form_layout = QFormLayout()
        form_layout.setVerticalSpacing(70)  # Increased vertical spacing
        input_layout.addLayout(form_layout)

        # Input fields for a, b, c, and speed factor with labels
        self.a_input = QLineEdit("0.05")
        self.b_input = QLineEdit("0.1")
        self.c_input = QLineEdit("14.0")
        self.speed_input = QLineEdit("10")
        self.file_name = QLineEdit("file1.dxf")

        # Checkbox
        self.dxf_check = QCheckBox()
        self.checkbox_status = self.dxf_check.isChecked()
        self.dxf_check.stateChanged.connect(self.update_checkbox_status)

        # Set the background color of the input boxes to white
        self.a_input.setStyleSheet("background-color: white; color: black;")
        self.b_input.setStyleSheet("background-color: white; color: black;")
        self.c_input.setStyleSheet("background-color: white; color: black;")
        self.speed_input.setStyleSheet("background-color: white; color: black;")
        self.file_name.setStyleSheet("background-color: white; color: black;")

        # Add form layout entries without extra spacing
        form_layout.addRow(QLabel("a:"), self.a_input)
        form_layout.addRow(QLabel("b:"), self.b_input)
        form_layout.addRow(QLabel("c:"), self.c_input)
        form_layout.addRow(QLabel("Speed Factor:"), self.speed_input)
        form_layout.addRow(QLabel("File name:"), self.file_name)
        form_layout.addRow(QLabel("Download .dxf:"), self.dxf_check)

        input_layout.addSpacerItem(QSpacerItem(20, 40, QSizePolicy.Minimum, QSizePolicy.Expanding))

        # Add buttons at the bottom
        button_layout = QVBoxLayout()
        input_layout.addLayout(button_layout)

        # Create buttons with white background
        update_button = QPushButton("Update Graph")
        update_button.setStyleSheet("background-color: white; color: black;")
        update_button.clicked.connect(self.update_graph)
        button_layout.addWidget(update_button)

        # Zoom in button
        zoom_in_button = QPushButton("Zoom In")
        zoom_in_button.setStyleSheet("background-color: white; color: black;")
        zoom_in_button.clicked.connect(self.rossler_canvas.zoom_in)
        button_layout.addWidget(zoom_in_button)

        # Zoom out button
        zoom_out_button = QPushButton("Zoom Out")
        zoom_out_button.setStyleSheet("background-color: white; color: black;")
        zoom_out_button.clicked.connect(self.rossler_canvas.zoom_out)
        button_layout.addWidget(zoom_out_button)

        # Initial plot
        self.update_graph()

    def clean_plot(self):
        self.rossler_canvas.clean_plot_rossler()
        print(f"Cleanup called for {self.__class__.__name__}")

    def update_graph(self):

        class InvalidSpeed(Exception):
            def __init__(self, message):
                super().__init__(message)

        try:
            a = float(self.a_input.text())
            b = float(self.b_input.text())
            c = float(self.c_input.text())
            speed_factor = float(self.speed_input.text())
            if speed_factor % 1 != 0 or not 1 <= speed_factor <= 20:
                raise InvalidSpeed('Speed value has to be an integer between 1 and 20.')
            else:
                speed_factor = int(speed_factor)
            file_name = str(self.file_name.text())

            global dxf_download

            dxf_download = 1 if self.checkbox_status == True else 0

            self.rossler_canvas.plot_rossler(a, b, c, file_name, speed_factor=speed_factor)

        except (Exception, RuntimeWarning, RuntimeError) as e:
            self.rossler_canvas.clean_plot_rossler()  # Show the empty grid when an error occurs
            error_dialog = QErrorMessage(self)
            error_dialog.showMessage("Please enter valid numerical values for a, b, c, and Speed Factor. Error: " + str(e))

    @Slot()
    def update_checkbox_status(self):
        # Update the custom checkbox_status attribute
        self.checkbox_status = self.dxf_check.isChecked()

# Main function to run the app
def main():
    app = QApplication(sys.argv)
    window = MainWindowRossler()
    window.show()
    sys.exit(app.exec())


if __name__ == "__main__":
    main()
