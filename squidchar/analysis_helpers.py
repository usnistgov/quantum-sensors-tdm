import re
import warnings
from dataclasses import dataclass
import numpy as np
from scipy import stats


def atoi(text):
    return int(text) if text.isdigit() else text

def natural_keys(text):
    '''
    alist.sort(key=natural_keys) sorts in human order, i.e., 1,2,3,10,11,20 instead of 1,10,11,2,20,3
    http://nedbatchelder.com/blog/200712/human_sorting.html
    (See Toothy's implementation in the comments)
    https://stackoverflow.com/questions/5967500/how-to-correctly-sort-a-string-with-a-number-inside
    '''
    return [ atoi(c) for c in re.split(r'(\d+)', text) ]

@dataclass
class DacCircuit:
    r: float = 1 # plain r is always the resistance in series with the voltage source
    dac_bits: int = 14
    dac_volts: float = 1

    def dac_to_v(self, dac):
        try: # the try except is for when I make self.r a numpy array and then it gives a "truth is ambiguous" error
            # when I say np.array[1,2,3] == 4. I know that making self.r a numpy array is not allowed by the type annotation
            # ugh.
            if self.r == type(self).r:
                warnings.warn(f"your {type(self)} resistance may not have been calibrated: 1% error potentially")
        except ValueError: 
            # assume it's a numpy array
            if np.all(self.r==self.r[0]):
                warnings.warn(f"The resistances in your {type(self)} may not be calibrated")
        try:
            if self.dac_volts == type(self).dac_volts:
                warnings.warn(f"your {type(self)} dac_volts may not have been calibrated: potential for 10% error")
        except ValueError: 
            # assume it's a numpy array
            if np.all(self.dac_volts==self.dac_volts[0]):
                warnings.warn(f"The dac volts in your {type(self)} may not be calibrated")
        return dac * self.dac_volts / (2**self.dac_bits - 1)

    def dac_to_i(self, dac):
        return self.dac_to_v(dac) / self.r

@dataclass
class SquidFeedbackCircuit(DacCircuit):
    r: float = 2000
    m: float = 4 
    def dac_to_i(self, ssa_fb):
        # This is CRATE feedback.
        # Also theoretically the value you get back will have
        # an arbitrary offset, so maybe subtract a zero point first.
        return self.dac_to_v(ssa_fb) / self.m / self.r

    def ssa_fb_to_sq1_i(self, ssa_fb):
        return self.dac_to_i(ssa_fb)


@dataclass
class SeriesArrayCircuit(SquidFeedbackCircuit):
    # A single series array circuit
    m: float = 2.35 # M is M_in/M_fb 2.35 is the value for sa13ax, which is in sumo 1.
    r: float = 5100 # this r is resistance in series with ssafb


@dataclass
class SquidBiasCircuit(DacCircuit):
    r: float = 5100 
    shunt_r: float = 1
    series_r: float = 0.5
    dac_bits: int = 16
    dac_volts: float = 2.5

    def sq1b_to_i_closed(self, sq1_bias):
        # sq1 is biased via tower
        # when all switches are closed, we can assume all the
        # current goes through the switches.
        return self.dac_to_i(sq1_bias)

@dataclass
class RowSelectCircuit(DacCircuit):
    r: float = 1000

@dataclass
class InputCircuit(DacCircuit):
    r: float = 10000 

def align_ramp(data, ramp_row=-1):
    """
    Measurements of time series for different bias values will have different
    phases with respect to thie triangle signal. This routine reads the triangle
    and syncs all the data.
    We assume data is an array indexed by [bias, fb/err, column, row, time]
    :param ramp_row: optionally specify which row the triangle signal was echoed to during data collection.
        If this parameter is not specified we assume it's on the last row. 
    """
    for i in range(data.shape[0]):
        data_run = data[i,0] # simplify no. of indices by extracting the only one 
        # we are looking at right now: feedback of whichever bias run are we on
        aligned = align_single_ramp(data_run,ramp_row)
        data[i] = aligned
    return data

def align_single_ramp(data,ramp_row):
    # input array should have indices [column, row, time]
    ramp = data[0,ramp_row] # all column ramps should be same, look only at 0
    # though the crate CAN get out of sync...
    ramp_min = np.min(ramp) # probably 0 but better to be general
    start_idx = 0
    if ramp[0] == ramp_min and ramp[-1] == ramp_min:
        # this is the edge case.
        # If that conditional is true, np.argmin will return 0 though the beginning
        # of the ramp is actually near the end of the array.
        # So we flag the rest of the data points near the beginning of the array
        # that are equal to the min value
        print("you won the ramp alignment edge case lottery!")
        while ramp[start_idx] == ramp_min:
            start_idx+= 1 # there's certainly a better way to do this but it's not worth it
            # this while loop will run one in 8192 times under normal conditions
            # and will only take one step.
            # however now there's another cryostat that has its default triangle params 
            # having dwell=4 meaning it stays for 16 points at each dac value
            # so this while loop will run 1 in 512 times and take an average of maybe like 8 steps
            # If you forgot to activate your ramp, this function will raise an IndexError
    min_idx = ramp[start_idx:].argmin() + start_idx
    return np.roll(data, -min_idx, axis=2)

def triangle_dwell_time_averaging(data,ramp_row):
    """
    if you set your triangle dwell value to anything other than 0, multiple data
    points will be collected at the same ramp value. When plotted, this tends to look
    like several points on a vertical line at each x value.

    Use this function to decimate it down to a single averaged point.

    Be sure to align the data first with align_single_ramp 

    NIST Rchat generated this with model Beam-1.0-501B-A23B-NVFP4 
    and I tidied, tested and annotated it.
    """
    # time series data has indices column, row, time
    ramps = data[:,ramp_row]
    steps = np.unique(ramps[0]) 
    mask = ramps[:,None,:] == steps[None,:,None] 
    # mask is a [columns, len(steps), time] shaped boolean array
    # of whether that column/time is on that step
    counts = mask.sum(axis=2) 
    # print(counts.max())
    # counts is a [columns, len(steps)] array of how many data points
    # were taken at that step value. At first I thought that they should
    # all have the same count, but the triangle generator spends half as much 
    # time at the minimum and maximum points of the triangle
    result = (data @ mask.transpose(0,2,1)) / counts[:,None] # This is the line that I truly wouldn't have been able to come up with
    # it is equivalent to
    # result = np.einsum("cst,cbt->csb", aligned_data, mask, optimize=True)/counts[:,None]
    # but I never figured out einsums and I'm rusty on matrix multiplication.
    return result 

def greedy_linear_fit(
    x_data,
    y_data,
    step_size,
    start_idx=0,
    first_fit_n_steps=2
):
    """
    Starting at "start_idx" attempt to find a linear region in the data.
    this works by performing multiple linear fits with number of points as multiples of step_size,
    then looking for a minimum in the fit's standard error. 

    X_data and Y_data should be ndarrays, and the fits will be performed along axis 0.
    The smallest linear fit will have number of points = step_size*first_fit_n_steps to avoid overfitting.

    Returns slopes, intercepts, number of data points used
    """
    axis=0 # could parameterize this but it requires remembering how to do arbitrary-dimensional indexing
    regressions_list = []
    for i in range(first_fit_n_steps*step_size+start_idx, x_data.shape[axis], step_size):
        regr=stats.linregress(x_data[start_idx:i], y_data[start_idx:i], axis=axis) # axis==0 for now
        regressions_list.append(regr)
    regr_errs = np.array([regr.stderr for regr in regressions_list])
    regr_slopes = np.array([regr.slope for regr in regressions_list])
    regr_intercepts = np.array([regr.intercept for regr in regressions_list])
    # the regression error should shrink until ic as we add more points on the line and then start growing again
    # when we start addign points that aren't on the line.
    best_fit_indices = np.argmin(regr_errs, axis=0, keepdims=True)
    best_slopes = np.take_along_axis(regr_slopes, best_fit_indices, axis=0).squeeze()
    best_intercepts = np.take_along_axis(regr_intercepts, best_fit_indices, axis=0).squeeze()
    #print(best_fit_indices)
    number_of_points = (best_fit_indices+first_fit_n_steps)*step_size
    return best_slopes, best_intercepts, number_of_points
    
    
def _ic_from_corrected_iv(
    data_i,
    data_v,
    iterations
):
    """
    Backend method that does actual ic fitting.

    data_i and data_v need to have been corrected for parasitic and series resistances
    before passing them to this function.
    """
    # in the old code, 12 linear fits were performed on different ranges of the data
    # the data with maximum Rdyn (v/i slope) is chosen, and the intercept of the fit to the v=0 axis is stored
    
    ic_points_per_it = (data_i.shape[0])//iterations
    # carl only considered the last 3/4 of the array. Is there a better cutoff?
    # I don't see any good reason not to just consider the whole array.
    regressions_list = []

    for i in range(iterations):
        #starting from the top of the array, do linear fits on segments of it
        end_idx = data_i.shape[0]-i*ic_points_per_it
        start_idx = end_idx-ic_points_per_it
        regr_result = stats.linregress(data_i[start_idx:end_idx],data_v[start_idx:end_idx],axis=0)
        regressions_list.append(regr_result)
    regr_slopes = np.array([regr.slope for regr in regressions_list])
    regr_intercepts = np.array([regr.intercept for regr in regressions_list])
    ics = -regr_intercepts/regr_slopes
    ic_idx = np.argmax(regr_slopes,axis=0,keepdims=True)
    # the fit we want to use for calculating ic is the one with the steepest slope
    ic = np.take_along_axis(ics,ic_idx,axis=0).squeeze() # squeeze removes dimensions of length 1
    return ic

def compute_ics(
    dev_max_i, 
    dev_max_v, 
    dev_min_i, 
    dev_min_v,
    ic_iterations=16, # TODO: allow specifying number of fit points, and then calculate overlapping regions to perform fits on
):
    """
    Convenience function that handles some of the logic associated with ic computation,
    especially the assumption that only the "max" data is used for fitting the residual resistance
    to be subtracted from the IV curve before looking for ic
    Returns arrays of ic_max, ic_min, and the resistance we subtracted before fitting
    """
    rs_rp_slope, _, _ = greedy_linear_fit(dev_max_i, dev_max_v,5)
    # This is the fit that is plotted in the existing device report
    
    # Now that we have rs+rp, we can subtract it to "correct" the data
    # dev_max_i still has indices [bias_step_number, column, row_sequence]
    # rs_rp_max_fit.slope has indices [column, row sequence] so I think this should work.
    v_max_corr = dev_max_v - dev_max_i*rs_rp_slope
    v_min_corr = dev_min_v - dev_min_i*rs_rp_slope # this is definitely what carl was doing, but I don't know if it's right.
    # I think it is. The "max" (referring to max current) curve has a much better linear region. The min curve barely has a linear region at all.

    #with the corrected voltage data in tow we can now find Ic
    icmax = _ic_from_corrected_iv(dev_max_i, v_max_corr, ic_iterations)
    icmin = _ic_from_corrected_iv(dev_min_i, v_min_corr, ic_iterations)

    return icmax,icmin,rs_rp_slope