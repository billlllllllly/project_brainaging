import nibabel as nib
import numpy as np

class MRIDATA:
    def __init__(self, filepath):
        nifti_img = nib.load(filepath)
        self.mri_array = nifti_img.get_fdata()
        self.datashape = self.mri_array.shape

    def _parse_axis_index(self, key, dim_size, is_x_axis=False):
        """
        Helper method to handle 1-based indexing, slicing, and X-axis flipping.
        """
        if isinstance(key, slice):
            # Handle slice notation like ':' or '1:10'
            start = key.start - 1 if key.start is not None else None
            stop = key.stop - 1 if key.stop is not None else None
            step = key.step

            if is_x_axis:
                # Flipping a slice along the X axis requires inverting indices and step direction
                # Standard slice range: [start:stop:step]
                # Inverted range: [(size - 1 - start) : (size - 1 - stop) : -step]
                full_start = 0 if start is None else start
                full_stop = dim_size if stop is None else stop
                step_val = 1 if step is None else step

                inv_start = dim_size - 1 - full_start
                inv_stop = dim_size - 1 - full_stop

                # Adjust stop boundary for negative stepping in numpy
                inv_stop_adj = None if inv_stop < 0 else inv_stop
                return slice(inv_start, inv_stop_adj, -step_val)
            else:
                return slice(start, stop, step)

        elif isinstance(key, (int, np.integer)):
            # Handle single integer indexing (1-based to 0-based)
            idx = key - 1
            if is_x_axis:
                idx = (dim_size - 1) - idx
            return idx

        elif key is Ellipsis or key == slice(None):
            if is_x_axis:
                return slice(None, None, -1)
            return slice(None)

        else:
            raise TypeError(f"Invalid index type: {type(key)}")

    def __getitem__(self, key):
        # Unpack key if passed as tuple (x, y, z)
        if isinstance(key, tuple):
            x, y, z = key
        else:
            x, y, z = key, slice(None), slice(None)

        x_idx = self._parse_axis_index(x, self.datashape[0], is_x_axis=True)
        y_idx = self._parse_axis_index(y, self.datashape[1], is_x_axis=False)
        z_idx = self._parse_axis_index(z, self.datashape[2], is_x_axis=False)

        return self.mri_array[x_idx, y_idx, z_idx]

    @property
    def shape(self):
        return self.datashape