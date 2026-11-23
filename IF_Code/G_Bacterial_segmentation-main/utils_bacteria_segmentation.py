import os
from scipy.ndimage.filters import gaussian_filter
import SimpleITK as sitk
from wavelet_bgr import WaveletBGR
from functools import partial
import numpy as np
from scipy.signal import convolve2d
from skimage.morphology import closing, disk, remove_small_objects
from skimage.measure import label as skim_label
from skimage.measure import regionprops

def n4_illum_correction(img, RATIO=1.5, FILTERINGSIZE=50):
    """ from CellTK_v1 preprocess_operation
    Implementation of the N4 bias field correction algorithm.
    Takes some calculation time. It first calculates the background using adaptive_thesh.
    """
    bw = adaptive_thresh(img, R=RATIO, FILTERINGSIZE=FILTERINGSIZE)
    img = homogenize_intensity_n4(img, ~bw)
    return img

def background_subtraction_wavelet_hazen(img, THRES=100, ITER=5, WLEVEL=6, OFFSET=50):
    """ from CellTK_v1 preprocess_operation
    Wavelet background subtraction.
    """
    back = wavelet_subtraction_hazen(img.astype(np.float32), ITER=ITER, THRES=THRES, WLEVEL=WLEVEL)
    img = img - back
    return convert_positive(img, OFFSET)

def curvature_anisotropic_smooth(img, NITER=10):
    """ from CellTK_v1 preprocess_operation """
    fil = sitk.CurvatureAnisotropicDiffusionImageFilter()
    fil.SetNumberOfIterations(NITER)
    simg = sitk.GetImageFromArray(img.astype(np.float32))
    sres = fil.Execute(simg)
    return sitk.GetArrayFromImage(sres)


# filters

def adaptive_thresh(img, R=1, FILTERINGSIZE=50):
    """ from CellTK_v1 preprocess_utils
    Segment as a foreground if pixel is higher than ratio * blurred image.
    If you set R=10, it will pick a pixel if a pixel in the raw image is at
    least 10% brighter than the blurred image.
    """
    fim = gaussian_filter(img, FILTERINGSIZE)
    bw = img > (fim * (1. + R/100.))
    return bw

def homogenize_intensity_n4(img, background_bw):
    """ from CellTK_v1 preprocess_utils """
    simg = sitk.GetImageFromArray(img.astype(np.float32))
    sbw = sitk.GetImageFromArray((background_bw).astype(np.uint8))
    fil = sitk.N4BiasFieldCorrectionImageFilter()
    cimg = fil.Execute(simg, sbw)
    return sitk.GetArrayFromImage(cimg)

def wavelet_subtraction_hazen(img, ITER=5, THRES=100, WLEVEL=6):
    """ from CellTK_v1 preprocess_utils """
    wb = WaveletBGR(padding_mode='sym')
    f = partial(wb.estimateBG, iterations=ITER, threshold=THRES, wavelet_level=WLEVEL)
    background = remove_odd_addback(img, f)
    return background

def remove_odd_addback(img, func):
    """ from CellTK_v1 preprocess_utils """
    rshape, cshape = img.shape
    if not rshape % 2 == 0:
        img = img[:-1, :]
    if not cshape % 2 == 0:
        img = img[:, :-1]
    img = func(img)
    if not rshape % 2 == 0:
        output = np.zeros((img.shape[0]+1, img.shape[1]))
        output[:-1, :] = img
        output[-1, :] = img[-1, :]
        img = output
    if not cshape % 2 == 0:
        output = np.zeros((img.shape[0], img.shape[1]+1))
        output[:, :-1] = img
        output[:, -1] = img[:, -1]
        img = output
    return img

def convert_positive(img, OFFSET=50):
    """ from CellTK_v1 preprocess_utils 
    OFFSET prevents the error when transforming image to log scale.
    """
    img[img < OFFSET] = OFFSET
    # img = img + OFFSET
    return img

def segment_bacteria_nuc_link(nuc, img, slen=3, SIGMA=0.5, THRES=20, CLOSE=3, MINAREA=2, 
                     SEGMENT='highpass', dist=25, ASSIGN=True):
    """ from CellTK_v1 subdetect_operation
    Segment bacteria using high pass filter or constant thresholding and assign to closest nucleus

    Args:
        nuc (numpy.ndarray): nuclear mask labels
        img (numpy.ndarray): image in bacterial channel
        slen (int): Size of Gaussian kernel
        SIGMA (float): Standard deviation for Gaussian kernel
        THRES (int): Threshold pixel intensity fo real signal 
        CLOSE (int): Radius for disk used to return morphological closing of the image
                     (dilation followed by erosion to remove dark spots and connect bright cracks)
        THRESCHANGE (int): argument unnecessary? 
        MINAREA (int): minimum area in pixels for a bacterium 
        dist (int): acceptable distance bac can be from mask 
        SEGMENT: choose one of 'highpass' or 'constant'.
        ASSIGN: If False, it does not assign to closest nucleus. 
    Returns:
        labels (numpy.ndarray[np.uint16]): bacterial mask labels  

    """
    if SEGMENT == 'highpass':
        labels = label_high_pass(img, slen=slen, SIGMA=SIGMA, THRES=THRES, CLOSE=CLOSE)
    elif SEGMENT == 'constant':
        labels = constant_thres(img, THRES=THRES)
    
    if not ASSIGN:
        labels = remove_small_objects(labels, MINAREA)
        return labels.astype(np.uint16)
    if labels.any():
        labels, comb, nuc_prop, nuc_loc = label_nearest(img, labels, nuc, dist)
    
    labels = remove_small_objects(labels, MINAREA)
    return labels.astype(np.uint16)

def segment_bacteria_cyto_link(cyto, img, slen=3, SIGMA=0.5, THRES=20, CLOSE=3, MINAREA=2, 
                     SEGMENT='highpass', ASSIGN=True):
    """ Segment bacteria using high pass filter or constant thresholding and assign to cytoplasm
        mask that it overalps with

    Args:
        cyto (numpy.ndarray): cytoplasm mask labels
        img (numpy.ndarray): image in bacterial channel
        slen (int): Size of Gaussian kernel
        SIGMA (float): Standard deviation for Gaussian kernel
        THRES (int): Threshold pixel intensity fo real signal 
        CLOSE (int): Radius for disk used to return morphological closing of the image
                     (dilation followed by erosion to remove dark spots and connect bright cracks)
        THRESCHANGE (int): argument unnecessary? 
        MINAREA (int): minimum area in pixels for a bacterium 
        SEGMENT: choose one of 'highpass' or 'constant'.
        ASSIGN: If False, it does not assign to a cytoplasm mask. 
    Returns:
        labels (numpy.ndarray[np.uint16]): bacterial mask labels  

    """
    if SEGMENT == 'highpass':
        labels = label_high_pass(img, slen=slen, SIGMA=SIGMA, THRES=THRES, CLOSE=CLOSE)
    elif SEGMENT == 'constant':
        labels = constant_thres(img, THRES=THRES)
    
    if not ASSIGN:
        labels = remove_small_objects(labels, MINAREA)
        return labels.astype(np.uint16)
    if labels.any():
        labels = label_cyto_overlap(img, labels, cyto)
    
    labels = remove_small_objects(labels, MINAREA)
    return labels.astype(np.uint16)

def skilabel(bw, conn=1):
    '''from CellTK_v1 subdetect_utils
    original label might label any objects at top left as 1. To get around this pad it first.'''
    #bw = np.pad(bw, pad_width=1, mode='constant', constant_values=False)
    label = skim_label(bw, connectivity=conn)
    #label = label[1:-1, 1:-1]
    return label

def calc_high_pass_kernel(slen, SIGMA):
    """ from CellTK_v1 subdetect_utils
    For Bacteria"""
    temp = np.zeros((slen, slen))
    temp[int(slen/2), int(slen/2)] = 1
    gf = gaussian_filter(temp, SIGMA)
    norm = np.ones((slen, slen))/(slen**2)
    return gf - norm

def calc_high_pass(img, slen, SIGMA):
    """ from CellTK_v1 subdetect_utils
    For Bacteria"""
    kernel = calc_high_pass_kernel(slen, SIGMA)
    cc = convolve2d(img, kernel, mode='same')
    return cc

def label_high_pass(img, slen=3, SIGMA=0.5, THRES=50, CLOSE=3):
    """from CellTK_v1 subdetect_utils
    For Bacteria"""
    cc = calc_high_pass(img, slen, SIGMA)
    cc[cc < 0] = 0
    cc_binary = cc > THRES
    la = closing(cc_binary)#, disk(CLOSE))
    la = skilabel(la, conn=1)
    return la

def label_nearest(img, label, nuc, DISTHRES=25):
    """ from CellTK_v1 subdetect_utils
    Label objects to the nearest nuc.
    """
    nuc_prop = regionprops(nuc, cache=False)
    bact_prop = regionprops(label, cache=False)
    nuc_loc = [i.centroid for i in regionprops(nuc, cache=False)]
    bact_loc = [i.centroid for i in regionprops(label, cache=False)]
    dist = pairwise_distance(nuc_loc, bact_loc)
    min_dist_arg = np.argmin(dist, axis=0)
    template = np.zeros(img.shape, np.uint16)
    for num, (idx, bact) in enumerate(zip(min_dist_arg, bact_prop)):
        if dist[idx, num] < DISTHRES:
            template[bact.coords[:, 0], bact.coords[:, 1]] = nuc_prop[idx].label
    comb = np.max(np.dstack((template, nuc)), axis=2).astype(np.uint16)
    return template, comb, nuc_prop, nuc_loc

def pairwise_distance(loc1, loc2):
    """ from CellTK_v1 subdetect_utils """
    xprev = [i[0] for i in loc1]
    yprev = [i[1] for i in loc1]
    xcurr = [i[0] for i in loc2]
    ycurr = [i[1] for i in loc2]
    xprevTile = np.tile(xprev, (len(xcurr), 1))
    yprevTile = np.tile(yprev, (len(ycurr), 1))
    return abs(xprevTile.T - xcurr) + abs(yprevTile.T - ycurr)

def constant_thres(img, THRES=2000, NEG=False):
    """ from CellTK_v1 segment_operation
    take pixel above THRES as a foreground.

    Examples:
        >>> img = np.zeros((3, 3))
        >>> img[0, 0] = 10
        >>> img[2, 2] = 10
        >>> example_thres(img, None, THRES=5)
        array([[1, 0, 0],
               [0, 0, 0],
               [0, 0, 2]])
    """
    if NEG:
        return label(img < THRES)
    return label(img > THRES)

def whitetophat_filter(img, radius=5):
    # convert img to sitk format
    img_sitk = sitk.GetImageFromArray(img)
    kernel = sitk.sitkBall
    radius = [radius] * img_sitk.GetDimension() # this will give [2,2]
    filtered_img = sitk.WhiteTopHat(img_sitk, radius, kernel)
    return sitk.GetArrayFromImage(filtered_img)

def label_cyto_overlap(img, labels, cyto):
    """Label bacteria objects based on cytoplasm mask they overlap with.
    """

    bact_prop = regionprops(labels, cache=False)
    bact_loc = [i.centroid for i in regionprops(labels, cache=False)]
    overlap = _label_overlap(cyto, labels)
    # identify cyto label that gives max overlap with bacteria label
    max_value_arg = np.argmax(overlap, axis=0)
    # the overlap matrix will include all labels up to them max label i.e. if 5,6 are labels it will include 0-6
    # find unique labels and then use these to select out relevant values from max_value_arg
    bact_all_labels = np.unique(labels)
    bact_labels = bact_all_labels[bact_all_labels != 0]
    new_label_set = max_value_arg[bact_labels]
    # create a new bacteria label image that is the same size as the original
    template = np.zeros(img.shape, np.uint16)
    for idx, bact in zip(new_label_set, bact_prop):
        template[bact.coords[:, 0], bact.coords[:, 1]] = idx
    return template

def _label_overlap(x, y):
    """ From cellpose.metrics
    Fast function to get pixel overlaps between masks in x and y.
    
    Args:
        x (np.ndarray, int): Where 0=NO masks; 1,2... are mask labels.
        y (np.ndarray, int): Where 0=NO masks; 1,2... are mask labels.

    Returns:
        overlap (np.ndarray, int): Matrix of pixel overlaps of size [x.max()+1, y.max()+1].
    """
    # put label arrays into standard form then flatten them
    #     x = (utils.format_labels(x)).ravel()
    #     y = (utils.format_labels(y)).ravel()
    x = x.ravel()
    y = y.ravel()

    # preallocate a "contact map" matrix
    overlap = np.zeros((1 + x.max(), 1 + y.max()), dtype=np.uint)

    # loop over the labels in x and add to the corresponding
    # overlap entry. If label A in x and label B in y share P
    # pixels, then the resulting overlap is P
    # len(x)=len(y), the number of pixels in the whole image
    for i in range(len(x)):
        overlap[x[i], y[i]] += 1
    return overlap