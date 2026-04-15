
import sys
import cv2
import numpy as np

from PyQt5 import QtWidgets, uic, QtGui
from PyQt5.QtWidgets import QFileDialog, QMessageBox
from PyQt5.QtGui import QPixmap


# ---------------------------------------------------------------------------
# Load UI file at runtime (no need for a generated design.py)
# ---------------------------------------------------------------------------
qtcreator_file = "design.ui"
Ui_MainWindow, QtBaseClass = uic.loadUiType(qtcreator_file)


class DesignWindow(QtWidgets.QMainWindow, Ui_MainWindow):
    """Main application window for edge-detection TP."""

    def __init__(self):
        super(DesignWindow, self).__init__()
        self.setupUi(self)

        # Internal state
        self.image_path: str = ""          # Path of the loaded image
        self.gray_image: np.ndarray = None # Grayscale image (NumPy)
        self.gradient_mag: np.ndarray = None  # Last computed gradient magnitude (uint8)

        # ── Connect signals ──────────────────────────────────────────────
        self.BrowseBtn.clicked.connect(self.get_image)
        self.ValidateFilterBtn.clicked.connect(self.apply_first_derivative)
        self.ValidateThreshBtn.clicked.connect(self.compute_gradient_edges)
        self.LaplacienBtn.clicked.connect(self.apply_laplacian)
        self.LoGBtn.clicked.connect(self.apply_log)
        self.CannyBtn.clicked.connect(self.apply_canny)

    # -----------------------------------------------------------------------
    # Utility helpers
    # -----------------------------------------------------------------------

    def makeFigure(self, label_widget: QtWidgets.QLabel, img: np.ndarray):
        """Display a NumPy image (grayscale or BGR) inside a QLabel widget."""
        pixmap = self.cvToPixmap(img)
        label_widget.setPixmap(pixmap)
        label_widget.setScaledContents(True)

    def cvToPixmap(self, img_opencv: np.ndarray) -> QPixmap:
        """Convert an OpenCV image (NumPy array) to QPixmap for display."""
        if img_opencv is None:
            return QPixmap()

        if len(img_opencv.shape) == 2:
            # Grayscale
            h, w = img_opencv.shape
            q_img = QtGui.QImage(
                img_opencv.data, w, h, w,
                QtGui.QImage.Format_Grayscale8
            )
        else:
            # Color BGR → RGB
            img_rgb = cv2.cvtColor(img_opencv, cv2.COLOR_BGR2RGB)
            h, w, ch = img_rgb.shape
            q_img = QtGui.QImage(
                img_rgb.data, w, h, w * ch,
                QtGui.QImage.Format_RGB888
            )

        return QPixmap.fromImage(q_img)

    def _require_image(self) -> bool:
        """Show a warning and return False if no image has been loaded yet."""
        if self.gray_image is None:
            QMessageBox.warning(
                self, "Aucune image",
                "Veuillez d'abord sélectionner une image."
            )
            return False
        return True

    # -----------------------------------------------------------------------
    # 3.1 – Image loading
    # -----------------------------------------------------------------------

    def get_image(self):
        """Open a file dialog, load the chosen image and display it in grayscale."""
        path, _ = QFileDialog.getOpenFileName(
            self,
            "Sélectionner une image",
            "",
            "Images (*.jpg *.jpeg *.png)"
        )
        if not path:
            return  # User cancelled

        self.image_path = path
        img_bgr = cv2.imread(path)
        if img_bgr is None:
            QMessageBox.critical(self, "Erreur", f"Impossible de lire :\n{path}")
            return

        self.gray_image = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
        self.gradient_mag = None  # Reset previous result

        self.makeFigure(self.GrayImg, self.gray_image)

    # -----------------------------------------------------------------------
    # 3.2 – First derivative: Prewitt / Sobel
    # -----------------------------------------------------------------------

    def apply_first_derivative(self):
        """Compute gradient magnitude using Prewitt or Sobel and display it."""
        if not self._require_image():
            return

        img = self.gray_image

        if self.radioPrewitt.isChecked():
            # ── Prewitt kernels ──────────────────────────────────────────
            Hx = np.array([[-1,  0,  1],
                           [-1,  0,  1],
                           [-1,  0,  1]], dtype=np.float64)
            Hy = np.array([[-1, -1, -1],
                           [ 0,  0,  0],
                           [ 1,  1,  1]], dtype=np.float64)

            gx = cv2.filter2D(img, cv2.CV_64F, Hx)
            gy = cv2.filter2D(img, cv2.CV_64F, Hy)

        else:
            # ── Sobel kernels ────────────────────────────────────────────
            Hx = np.array([[-1, -2, -1],
                           [ 0,  0,  0],
                           [ 1,  2,  1]], dtype=np.float64)
            Hy = np.array([[-1,  0,  1],
                           [-2,  0,  2],
                           [-1,  0,  1]], dtype=np.float64)

            gx = cv2.filter2D(img, cv2.CV_64F, Hx)
            gy = cv2.filter2D(img, cv2.CV_64F, Hy)

            # Alternative: use the optimised OpenCV function
            # gx = cv2.Sobel(img, cv2.CV_64F, 1, 0, ksize=3)
            # gy = cv2.Sobel(img, cv2.CV_64F, 0, 1, ksize=3)

        # Gradient magnitude G = sqrt(Gx² + Gy²)
        mag = np.sqrt(gx ** 2 + gy ** 2)

        # Normalise to [0, 255] and convert to uint8 for display / thresholding
        mag_norm = cv2.normalize(mag, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)

        # Keep a reference for the thresholding step
        self.gradient_mag = mag_norm

        self.makeFigure(self.FilteredImg, mag_norm)

    # -----------------------------------------------------------------------
    # 3.3 – Gradient thresholding / binarisation
    # -----------------------------------------------------------------------

    def compute_gradient_edges(self):
        """Apply binary thresholding on the gradient magnitude."""
        if not self._require_image():
            return

        # Re-compute the gradient if it has not been computed yet
        if self.gradient_mag is None:
            self.apply_first_derivative()
            if self.gradient_mag is None:
                return

        # Read threshold values from the text fields
        try:
            t1 = int(self.Threshold_1.text().strip()) if self.Threshold_1.text().strip() else 37
        except ValueError:
            t1 = 37

        try:
            t2 = int(self.Threshold_2.text().strip()) if self.Threshold_2.text().strip() else 100
        except ValueError:
            t2 = 100

        # Clamp to valid [0, 255] range
        t1 = max(0, min(255, t1))
        t2 = max(0, min(255, t2))

        # cv2.threshold: pixels with magnitude > t1 become t2 (white)
        _, binary = cv2.threshold(
            self.gradient_mag, t1, t2,
            cv2.THRESH_BINARY
        )

        self.makeFigure(self.SegmentedImg, binary)

    # -----------------------------------------------------------------------
    # 3.4 – Second derivative methods
    # -----------------------------------------------------------------------

    def apply_laplacian(self):
        """Detect edges using the Laplacian operator."""
        if not self._require_image():
            return

        lap = cv2.Laplacian(self.gray_image, cv2.CV_64F)
        lap_abs = cv2.convertScaleAbs(lap)

        self.makeFigure(self.LaplacienImg, lap_abs)

    def apply_log(self):
        """Detect edges using the Laplacian of Gaussian (LoG)."""
        if not self._require_image():
            return

        # Step 1 – Gaussian smoothing to suppress noise
        blur = cv2.GaussianBlur(self.gray_image, (5, 5), 0)

        # Step 2 – Laplacian on the smoothed image
        log = cv2.Laplacian(blur, cv2.CV_64F)
        log_abs = cv2.convertScaleAbs(log)

        self.makeFigure(self.LoGImg, log_abs)

    def apply_canny(self):
        """Detect edges using the Canny algorithm."""
        if not self._require_image():
            return

        # Predefined thresholds (low=100, high=200)
        canny = cv2.Canny(self.gray_image, 100, 200)

        self.makeFigure(self.CannyImg, canny)


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    app = QtWidgets.QApplication(sys.argv)
    window = DesignWindow()
    window.show()
    sys.exit(app.exec_())