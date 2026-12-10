# -*- coding: utf-8 -*-
"""
Created on Mon Jan 20 16:33:52 2020

Calculate brain std

@author: willcx
"""


import pydicom

import pandas as pd
import numpy as np
import scipy
from matplotlib import pyplot as plt


from scipy.ndimage.morphology import binary_fill_holes, binary_opening, binary_erosion

import cv2

from medphunc.image_analysis.image_utility import window_std, apply_cv_roi, cv_roi_to_index
from medphunc.image_io.ct import rescale_ct_dicom, load_ct_folder


import logging
logger = logging.getLogger(__name__)

#%%

class Segmenter:
    
    data = {'tissue':{'threshold':(-30,30)},
            'bone':{'threshold':(200,2500)}
            }
    # Addtional options: 
    # ROI:
    # 'topleft':{'cv_roi':(z0,z1, cv_roi)}
    
    
    window_diameter = 20
    
    def __init__(self,
                 im,
                 z_input = 'all'):
        self.im = im
        self.set_z(z_input)
        self.im = self.im[self.z,]
    
    def set_z(self, z = 'all'):
        if z == 'all':
            if len(self.im.shape) == 3:
                self.z = np.arange(self.im.shape[0])
            else:
                self.z = 0
                self.im = im[np.newaxis,]
        else:
            self.z = z
        
    @classmethod
    def from_dicom(cls, dcm):
        return cls(dcm.pixel_array)
    
    @classmethod
    def from_nifti(cls, n, z = 'all'):
        # NOT IMPLEMENTED
        raise(ValueError('not implemented'))

    @classmethod
    def from_ct_folder(cls, folder, z = 'all'):
        im, d, end_points = load_ct_folder(folder)
        return cls(im, z)
        
    @classmethod
    def from_filename(cls, fn):
        d = pydicom.dcmread(fn)
        return cls(d.pixel_array)
    
    @classmethod
    def from_image(cls, im):
        return cls(im)

    @classmethod
    def from_image_stack(cls, imstack, z = 'all'):
        return cls(imstack, z)


    def generate_masks(self):
        for region, region_data in self.data.items():
            if 'threshold' in region_data:
                threshold = region_data['threshold']
                self.data[region]['mask'] = (self.im > threshold [0]) & (self.im < threshold[1])
                
            if 'cv_roi' in region_data:
                m = np.zeros(self.im.shape)
                i = cv_roi_to_index(region_data['cv_roi'])
                m[:,i[0]:i[1], i[2]:i[3]] = 1
                self.data[region]['mask'] = m==1
                
                
    
    def generate_std_map(self):
        self.im_std = np.array([window_std(self.im[i,], self.window_diameter) for i in range(self.im.shape[0])])

    def calculate_signal(self):
        for region, region_data in self.data.items():
            mask = self.data[region]['mask']
            vals = self.im[mask]
            self.data[region]['HU'] = scipy.stats.mode(vals).mode.mean()
        

    def calculate_noise(self):
        for region, region_data in self.data.items():
            mask = self.data[region]['mask']
            std_vals = self.im_std[mask]
            z = np.histogram(std_vals,
                             bins=200,
                             range=[np.percentile(std_vals, 3),
                                    np.percentile(std_vals,97)])
            std_mode = z[1][np.where(z[0]==z[0].max())][0]
            self.data[region]['noise'] = std_mode

            if std_mode == 0:
                logger.error('Calculated a standard deviation of 0, which is not plausible')

    def calculate_results(self):
        self.generate_masks()
        self.generate_std_map()
        self.calculate_noise()
        self.calculate_signal()
        results = pd.DataFrame(self.data).T
        self.results = results.drop(columns='mask')
        return self.results
        


#%%

class HeadNoise(Segmenter):
    
    data = {}
    
    def __init__(self,
                 im,
                 z_input = 'all'):
        self.im = im
        self.set_z(z_input)
        self.im = self.im[self.z,]
        self.segment_brain()
        self.calculate_results()
        
    def segment_brain(self, threshold=200):
        
        masks = []
        for i in range(self.im.shape[0]):
            
            mask = self.im[i,:] > threshold
            inner_mask = binary_fill_holes(mask) ^ mask
            inner_mask = binary_opening(inner_mask, iterations=24)
            inner_mask = binary_erosion(inner_mask, iterations=30)
            masks.append(inner_mask)
        mask = np.array(masks)
        if mask.sum() == 0:
            raise(ValueError("The segmentation of the image supplied contained was empty"))
        self.data['brain'] = {}
        self.data['brain']['mask'] = mask

#%%

def segment_head_to_inner_brain(im, threshold=200):
    mask = im > threshold
    inner_mask = binary_fill_holes(mask) ^ mask
    inner_mask = binary_opening(inner_mask, iterations=12)
    inner_mask = binary_erosion(inner_mask, iterations=18)
    return inner_mask
    
    
def calculate_head_noise_mode_from_image(im, threshold=200, window_diameter=20):

    inner_mask = segment_head_to_inner_brain(im, threshold)
    
    im_std = window_std(im, window_diameter)

    std_vals = im_std[inner_mask]
    
    #bin the pixel values, then find the most common bin
    z = np.histogram(std_vals, bins=200, range=[0,20])
    std_mode = z[1][np.where(z[0]==z[0].max())][0]
    if std_mode == 0:
        logger.error('Calculated a standard deviation of 0, which is not plausible')
    return std_mode

def calculate_head_noise_mode_from_dicom(d, threshold=200, window_diameter=20):
    '''
    Calculate the mode of the noise within the brain in an axial CT brain image

    Parameters
    ----------
    d : pydicom dataset
        Contain CT brain axial image data.
    threshold : int, optional
        Threshold for segmenting bone in CT head. The default is 200.

    Returns
    -------
    std_mode : float
        Mode of noise in the input image.

    '''
    im = rescale_ct_dicom(d)
    return calculate_head_noise_mode_from_image(im, threshold, window_diameter)


def calculate_head_noise_mode_from_file(fn, threshold=200):
    d = pydicom.dcmread(fn)
    return calculate_head_noise_mode_from_dicom(d)


def show_noise_thresholds(d, threshold=200):
    '''
    Calculate the mode of the noise within the specified region of a CT brain
    image, then plot the results

    Parameters
    ----------
    d : pydicom dataset
        Contain CT brain axial image data.
    threshold : int, optional
        Threshold for segmenting bone in CT head. The default is 200.

    Returns
    -------
    None

    '''
    im = rescale_ct_dicom(d)
    inner_mask = segment_head_to_inner_brain(im, threshold)
    im_std = window_std(im, 7)
    std_vals = im_std[inner_mask]
    
    #bin the pixel values, then find the most common bin
    plt.hist(std_vals,bins=50)
    plt.show()
    
    z = np.histogram(std_vals, bins=50)
    std_mode = z[1][np.where(z[0]==z[0].max())][0]
    

    ntiles = [10,20,30,40,50]
    cutoffs = np.percentile(std_vals, ntiles)
    
    cutoffs = np.concatenate([[std_mode], cutoffs])
    
    for ntile, cutoff in zip(ntiles, cutoffs):
        m = inner_mask * (im_std < cutoff)
        imm = im * m
        
        print(f'ntile:{ntile}\ncutoff:{cutoff}\n')
        plt.imshow(imm)
        plt.show()


def kernel_size_in_pixels(pixel_spacing, kernel_mm: float = 6) -> int:
    """
    Convert a square kernel size in mm into an odd number of pixels for ``window_std``.

    Parameters
    ----------
    pixel_spacing : sequence of float
        DICOM PixelSpacing (row spacing, column spacing) in mm.
    kernel_mm : float, optional
        Side length of the square kernel in mm. The default is 6.

    Returns
    -------
    int
        Kernel side in pixels, rounded to the nearest odd number (at least 3) so it is centred on
        each pixel.
    """
    px = kernel_mm / float(np.mean([float(s) for s in pixel_spacing]))
    n = int(round(px))
    if n % 2 == 0:
        n = n + 1 if px >= n else n - 1
    return max(n, 3)


def erode_mask_in_plane(mask: np.ndarray, iterations: int) -> np.ndarray:
    """
    Erode a 3D (z, y, x) mask slice by slice, so organ edges don't fall inside the noise kernel.

    Parameters
    ----------
    mask : np.ndarray
        Boolean mask, shape (z, y, x).
    iterations : int
        Pixels to remove from each in-plane edge. 0 returns the mask unchanged.

    Returns
    -------
    np.ndarray
        Eroded boolean mask.
    """
    if iterations <= 0:
        return mask.astype(bool)
    structure = np.zeros((3, 3, 3), dtype=bool)
    structure[1] = generate_binary_structure(2, 1)  # in-plane only: no erosion along z
    return binary_erosion(mask, structure=structure, iterations=iterations)


class MaskNoise(Segmenter):
    """
    Noise (mode of the local standard deviation) and HU inside arbitrary masks of a CT volume.

    ``Segmenter`` with the masks supplied by the caller instead of thresholds. The local standard
    deviation is ``window_std`` over a square ``window_diameter`` kernel, per axial slice, and the
    noise of a region is the histogram mode of those values inside its mask (``calculate_noise``).

    Parameters
    ----------
    im : np.ndarray
        CT volume in HU, shape (z, y, x).
    masks : dict of str to np.ndarray
        Boolean mask per region, each the same shape as ``im``. Empty masks are skipped and
        reported with ``noise`` and ``HU`` of None.
    window_diameter : int
        Kernel side in pixels, see ``kernel_size_in_pixels``.
    """

    def __init__(self, im: np.ndarray, masks: dict, window_diameter: int):
        if im.ndim != 3:
            raise ValueError(f'Expected a 3D volume, got shape {im.shape}')
        self.im = im
        self.z = np.arange(im.shape[0])
        self.window_diameter = window_diameter
        self.voxels = {name: int(np.count_nonzero(m)) for name, m in masks.items()}
        # Instance attribute: Segmenter.data is a class attribute shared by every instance
        self.data = {name: {'mask': m.astype(bool)} for name, m in masks.items() if self.voxels[name] > 0}
        for name, count in self.voxels.items():
            if count == 0:
                logger.info('Mask %s is empty; no noise reported for it', name)

    def calculate_results(self) -> dict:
        """
        Return ``{region: {'noise': float|None, 'HU': float|None, 'voxels': int}}``.
        """
        results = {name: {'noise': None, 'HU': None, 'voxels': count} for name, count in self.voxels.items()}
        if self.data:
            self.generate_std_map()
            self.calculate_noise()
            self.calculate_signal()
            for name, region in self.data.items():
                results[name]['noise'] = float(region['noise'])
                results[name]['HU'] = float(region['HU'])
        return results


def calculate_mask_noise(im: np.ndarray, masks: dict, pixel_spacing, kernel_mm: float = 6,
                         erode_mm: float | None = None, global_window: tuple | None = (0, 100)) -> dict:
    """
    Noise per region of a CT volume, plus 'global noise' over a HU window.

    Parameters
    ----------
    im : np.ndarray
        CT volume in HU, shape (z, y, x).
    masks : dict of str to np.ndarray
        Boolean mask per region (e.g. per organ), each the same shape as ``im``.
    pixel_spacing : sequence of float
        DICOM PixelSpacing in mm.
    kernel_mm : float, optional
        Side of the square noise kernel in mm. The default is 6.
    erode_mm : float or None, optional
        In-plane erosion applied to each region mask, in mm. None (default) erodes by half the
        kernel, so the kernel stays inside the region. 0 disables erosion.
    global_window : tuple of (low, high) or None, optional
        HU range (inclusive) for global noise, calculated over the whole volume. The default is
        the soft tissue window (0, 100). None skips it.

    Returns
    -------
    dict
        ``{'regions': {name: {'noise', 'HU', 'voxels'}}, 'global_noise': float|None,
        'global_voxels': int, 'kernel_pixels': int}``.
    """
    kernel_px = kernel_size_in_pixels(pixel_spacing, kernel_mm)
    if erode_mm is None:
        erode_px = kernel_px // 2
    else:
        erode_px = int(round(erode_mm / float(np.mean([float(s) for s in pixel_spacing]))))

    region_masks = {name: erode_mask_in_plane(m, erode_px) for name, m in masks.items()}
    if global_window is not None:
        low, high = global_window
        region_masks['__global__'] = (im >= low) & (im <= high)

    results = MaskNoise(im, region_masks, kernel_px).calculate_results()
    out = {'kernel_pixels': kernel_px, 'erosion_pixels': erode_px}
    if global_window is not None:
        g = results.pop('__global__')
        out['global_noise'] = g['noise']
        out['global_voxels'] = g['voxels']
    out['regions'] = results
    return out

#%%

if __name__ == '__main__':
    

    fn = 'M:/MedPhy/General/Export_2020-01-20_12-05-01/10000000/10000001/10000098/100000BC'
    
    d = pydicom.dcmread(fn)
    im = d.pixel_array
    show_noise_thresholds(d)


