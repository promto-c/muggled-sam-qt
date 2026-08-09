#!/usr/bin/env python3
# -*- coding: utf-8 -*-


# ---------------------------------------------------------------------------------------------------------------------
# %% Imports

from time import perf_counter
import cv2
import numpy as np


# ---------------------------------------------------------------------------------------------------------------------
# %% Classes


class DisplayWindow:
    """Class used to manage opencv window, mostly to make trackbars & callbacks easier to organize"""

    WINDOW_CLOSE_KEYS_SET = {ord("q"), 27}  # q, esc
    DEFAULT_RESIZE_STEP_PX = 50
    DEFAULT_MAX_SIZE_WH = (10000, 10000)

    def __init__(self, window_title, display_fps=60, limit_threading=True):

        # Clear any existing window with the same title
        # -> This forces the window to 'pop-up' when initialized, in case a 'dead' window was still around
        try:
            cv2.destroyWindow(window_title)
        except cv2.error:
            pass

        if limit_threading:
            self.limit_threading()

        # Store window state
        self.title = window_title
        self._frame_delay_ms = 1000 // display_fps
        self._last_display_ms = -self._frame_delay_ms
        self._enable_keypress_callbacks = True

        # Allocate variables for use of callbacks
        self._mouse_cbs = CallbackSequencer()
        self._using_mouse_cbs = False
        self._keypress_callbacks_dict: dict[int, callable] = {}

        # Fill in blank image to begin (otherwise errors before first image can cause UI to freeze!)
        # Note: WINDOW_AUTOSIZE is intentionally omitted to allow native window resize
        # Note: WINDOW_FREERATIO is required so that the displayed image fills the window
        # client area (and getWindowImageRect reports the full client size). Without it,
        # windows default to keeping the image aspect ratio (letterboxing) on resize!
        cv2.namedWindow(self.title, flags=cv2.WINDOW_GUI_NORMAL | cv2.WINDOW_FREERATIO)
        # Some backends ignore the namedWindow flag, so also set the aspect-ratio property directly
        try:
            cv2.setWindowProperty(self.title, cv2.WND_PROP_ASPECT_RATIO, cv2.WINDOW_FREERATIO)
        except (cv2.error, AttributeError):
            pass
        init_img = np.zeros((50, 50, 3), dtype=np.uint8)
        cv2.imshow(self.title, init_img)
        cv2.waitKey(1)

        # Track window client-area dimensions for resize detection
        # -> Starts as None so the first real image will trigger an initial resizeWindow() call
        self._prev_window_rect: tuple[int, int, int, int] | None = None
        self._window_resized_flag: bool = False

    def limit_threading(self, thread_limit=1):
        """
        Helper used to reduce opencv (often excessive) thread usage
        Note: this is a global setting, and may negatively affect other opencv functionality!
        """
        cv2.setNumThreads(thread_limit)
        return self

    def move(self, x, y):
        cv2.moveWindow(self.title, x, y)
        return self

    def resize(self, w, h):
        """Best-effort resize of the native window (client area) size"""
        try:
            cv2.resizeWindow(self.title, int(w), int(h))
        except cv2.error:
            pass
        return self

    def add_trackbar(self, trackbar_name, max_value, initial_value=0):
        return WindowTrackbar(self.title, trackbar_name, max_value, initial_value)

    def attach_mouse_callbacks(self, *callbacks):
        """
        Attach callbacks for handling mouse events
        Callback functions should have a call signature as folows:

            def callback(event: int, x: int, y: int, flags: int, params: Any) -> None:

                # Example to handle left-button down event
                if event == EVENT_LBUTTONDOWN:
                    print("Mouse xy:", x, y)

                return
        """

        # Record all the given callbacks
        self._mouse_cbs.add(*callbacks)

        # Attach callbacks to window for the first time, if needed
        if not self._using_mouse_cbs:
            cv2.setMouseCallback(self.title, self._mouse_cbs)
            self._using_mouse_cbs = True

        return self

    def attach_keypress_callback(self, keycode: int | str, callback):
        """
        Attach a callback for handling a keypress event
        Keycodes can be given as strings (i.e. the actual key, like 'a') or for
        keys that don't have simple string representations (e.g. the Enter key),
        the raw keycode integer can be given. To figure out what these are,
        print out the window keypress result while pressing the desired key!

        Callbacks should have no input arguments and no return values!
        """
        if isinstance(keycode, str):
            keycode = ord(keycode.lower())
        self._keypress_callbacks_dict[keycode] = callback
        return self

    def toggle_keypress_callbacks(self, enable: bool | None = None):
        """Toggle keypress callbacks on/off"""
        self._enable_keypress_callbacks = not self._enable_keypress_callbacks if enable is None else enable
        return self

    def show(self, image, frame_delay_ms=None) -> tuple[bool, int]:
        """
        Function which combines both opencv functions: 'imshow' and 'waitKey'
        This is meant as a convenience function in cases where only a single window is being displayed.
        If more than one window is displayed, it is better to use 'imshow' and 'waitKey' separately,
        so that 'waitKey' is only called once!
        Returns:
            request_close, keypress
        """

        # Figure out frame delay (to achieve target FPS) if we're not given one
        if frame_delay_ms is None:
            curr_ms = int(1000 * perf_counter())
            time_elapsed_ms = curr_ms - self._last_display_ms
            frame_delay_ms = max(self._frame_delay_ms - time_elapsed_ms, 1)

        # On first real image, resize window to match rendered image size
        if self._prev_window_rect is None:
            img_h, img_w = image.shape[:2]
            if img_h > 50 or img_w > 50:
                cv2.resizeWindow(self.title, img_w, img_h)

        cv2.imshow(self.title, image)
        keypress = cv2.waitKey(int(frame_delay_ms)) & 0xFF
        self._last_display_ms = int(1000 * perf_counter())

        # Detect native window resize (e.g. user dragged window border)
        try:
            curr_rect = cv2.getWindowImageRect(self.title)
            if curr_rect is not None and len(curr_rect) == 4:
                if self._prev_window_rect is not None:
                    pw, ph = self._prev_window_rect[2], self._prev_window_rect[3]
                    cw, ch = curr_rect[2], curr_rect[3]
                    if (pw, ph) != (cw, ch) and (cw, ch) != (0, 0):
                        self._window_resized_flag = True
                self._prev_window_rect = curr_rect
        except cv2.error:
            pass

        # Run keypress callbacks
        request_close = False
        if self._enable_keypress_callbacks:
            request_close = keypress in self.WINDOW_CLOSE_KEYS_SET or not self._is_visible()
            for cb_keycode, cb in self._keypress_callbacks_dict.items():
                if keypress == cb_keycode:
                    cb()
                pass
            pass

        return request_close, keypress

    def get_size(self) -> tuple[int, int] | None:
        """Get the current client-area size as ``(width, height)``, if available."""
        if self._prev_window_rect is None or self._prev_window_rect[2] < 1 or self._prev_window_rect[3] < 1:
            return
        return self._prev_window_rect[2], self._prev_window_rect[3]

    def check_resized(self) -> bool:
        """
        Check if the native window was resized since the last call.
        Resets the internal flag after reading, so subsequent calls
        return False until another resize occurs.
        """
        was_resized = self._window_resized_flag
        self._window_resized_flag = False
        return was_resized

    def update_size(
        self,
        keypress: int = 0,
        min_size_wh: tuple[int, int] = (0, 0),
        max_size_wh: tuple[int, int] = DEFAULT_MAX_SIZE_WH,
        resize_step_px: int = DEFAULT_RESIZE_STEP_PX,
    ) -> tuple[int, int] | None:
        """
        Handle native resize events and +/- size keypresses.

        Returns the new client-area ``(width, height)`` when the window size
        should be reflected by the caller, otherwise returns ``None``.

        This method only manages window sizing. It intentionally does not know
        how the caller renders its contents, so render policy stays outside of
        ``DisplayWindow``.
        """
        was_resized = self.check_resized()
        current_size = self.get_size()
        if not current_size:
            return

        is_zoom_in = keypress == KEY.ZOOM_IN
        is_zoom_out = keypress == KEY.ZOOM_OUT
        if not (is_zoom_in or is_zoom_out):
            return current_size if was_resized else None

        min_w, min_h = min_size_wh
        max_w, max_h = max_size_wh
        win_w, win_h = current_size
        resize_delta = resize_step_px if is_zoom_in else -resize_step_px
        new_size = (
            min(max(win_w + resize_delta, min_w), max_w),
            min(max(win_h + resize_delta, min_h), max_h),
        )

        if new_size != current_size:
            self.resize(*new_size)
            return new_size

        return current_size if was_resized else None

    def update_fill_render_dict(self, render_limit_dict: dict, keypress: int = 0, min_size_wh=(0, 0)) -> dict:
        """
        Compatibility helper for callers rendering with ``h/w/stretch`` kwargs.

        Prefer :meth:`update_size` in new code so ``DisplayWindow`` remains
        independent of renderer-specific keyword arguments.
        """
        window_size = self.update_size(keypress, min_size_wh=min_size_wh)
        if window_size is None:
            return render_limit_dict

        win_w, win_h = window_size
        return {"h": win_h, "w": win_w, "stretch": True}

    def imshow(self, image):
        """Wrapper around opencv imshow, fills in 'winname' with the window title"""
        cv2.imshow(self.title, image)
        return self

    @classmethod
    def waitKey(cls, frame_delay_ms=1) -> tuple[bool, int]:
        """
        Wrapper around opencv waitkey (triggers draw to screen)
        Returns:
            request_close, keypress
        """

        keypress = cv2.waitKey(int(frame_delay_ms)) & 0xFF
        request_close = keypress in cls.WINDOW_CLOSE_KEYS_SET
        return request_close, keypress

    def close(self):
        return cv2.destroyWindow(self.title)

    @staticmethod
    def close_all():
        cv2.destroyAllWindows()

    def _is_visible(self) -> bool:
        """
        Return whether the OpenCV window is visible.
        """
        try:
            return cv2.getWindowProperty(self.title, cv2.WND_PROP_VISIBLE) >= 1
        except cv2.error:
            return False


class WindowTrackbar:
    """Class used to keep track of strings that opencv uses to reference trackbars on windows"""

    def __init__(self, window_name, trackbar_name, max_value, initial_value=0):

        self.name = trackbar_name
        self._window_name = window_name
        self._prev_value = int(initial_value)
        cv2.createTrackbar(trackbar_name, window_name, int(initial_value), int(max_value), lambda x: None)
        self._max_value = max_value
        self._read_lamda = lambda x: x

    def read(self):
        raw_value = cv2.getTrackbarPos(self.name, self._window_name)
        return self._read_lamda(raw_value)

    def write(self, new_value):
        safe_value = max(0, min(new_value, self._max_value))
        return cv2.setTrackbarPos(self.name, self._window_name, safe_value)

    def set_read_lambda(self, read_lambda):
        """
        Function which allows for setting function which is applied when reading
        values from the trackbar and can be used to map raw trackbar values to
        some other value range (including converting to different data types!)

        An example of a read lambda which divides the raw value by 100:
            read_lambda = lambda raw_value: raw_value/100
        """
        assert callable(read_lambda), "Must provide a 'read_lamda' which is function taking a single integer argument"
        try:
            read_lambda(0)
        except TypeError:
            raise TypeError("Window trackbar 'read_lambda' must take in only a single argument!")
        self._read_lamda = read_lambda
        return self


class CallbackSequencer:
    """
    Simple wrapper used to execute more than one callback on a single opencv window

    Example usage:

        # Set up window that will hold callbacks
        winname = "Display"
        cv2.namedWindow(winname)

        # Create multiple callbacks and combine into sequence so they can both be added to the window
        cb_1 = MakeCB(...)
        cb_2 = MakeCB(...)
        cb_seq = CallbackSequence(cb_1, cb_2)
        cv2.setMouseCallback(winname, cb_seq)
    """

    def __init__(self, *callbacks):
        self._callbacks = [cb for cb in callbacks]

    def add(self, *callbacks):
        self._callbacks.extend(callbacks)

    def __call__(self, event, x, y, flags, param) -> None:
        for cb in self._callbacks:
            cb(event, x, y, flags, param)
        return

    def __getitem__(self, index):
        return self._callbacks[index]

    def __iter__(self):
        yield from self._callbacks


# ---------------------------------------------------------------------------------------------------------------------
# %% Define window key codes


class KEY:

    LEFT_ARROW = 81
    UP_ARROW = 82
    RIGHT_ARROW = 83
    DOWN_ARROW = 84

    ESC = 27
    ENTER = 13
    BACKSPACE = 8
    SPACEBAR = ord(" ")
    TAB = ord("\t")

    ZOOM_IN = ord("=")
    ZOOM_OUT = ord("-")

    SHIFT = 225
    ALT = 233
    CAPSLOCK = 229
    # CTRL = None # No key code for this one surprisingly!?
