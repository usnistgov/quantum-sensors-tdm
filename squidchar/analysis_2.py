"""
Rewrite analysis.py 

"""
import matplotlib
from matplotlib import pyplot as plt
from glob import glob
import re
import yaml
from pathlib import Path
import numpy as np
from dataclasses import dataclass
import warnings
from scipy import stats,signal
import pandas as pd

from .analysis_helpers import natural_keys, SquidBiasCircuit, SeriesArrayCircuit, compute_ics
from .analysis_helpers import greedy_linear_fit, SquidFeedbackCircuit, InputCircuit, align_single_ramp
from .analysis_helpers import triangle_dwell_time_averaging, RowSelectCircuit

class SquidMuxQaAnalysis:
    """
    This object tries to keep track of parameters about the system and devices that are being
    analyzed. "pure math" functions have been moved to analysis_helpers.py, i.e. functions that 
    just take in arrays and output arrays and don't need to know about the devices themselves, like
    how many rows or columns there are.

    This object can load data, convert it to real units, and automate passing data to the pure math functions
    to extract usfeul parameters like parasitic, series, and normal resistances, switch and squid Ics, etc.

    This object does not allow you to plot the data. Plotting depends more strongly on the architecture
    under test, so here we'll just try to return data that's easy to plot and then make plotting scripts
    on a per-cryostat/per-architecture basis. (some cryostats are better off with one plot per chip, others are 
    better off with one plot per column, so it's hard to generalize plotting like you can with data)
    
    fields that eventually get added to this object:
    analyze_squid_1_bias_sweep:
        rn_plus_rs_plus_rp
        rs_plus_rp
        sq1_icmax
        sq1_icmin
        imod_max

    get_rpara_from_null_sweep:
        rpara

    calculate_switch_ics:
        switch_ics

    make_column_params_table:
        column_params_table

    make_row_params_table:
        row_params_table
        rseries
        rnormal

    I haven't kept good track of the order you should run things in. 
    I think it's as simple as get_rpara_from_null_sweep calculate_switch_ics and analyze_squid_1_bias_sweep
    need to happen before make_row_params_table or make_column_params_table, 
    and if you don't it'll raise an AttributeError
    """
    def __init__(self, config_file):
        with open(config_file) as yamlfile:
            self.config = yaml.load(yamlfile, Loader=yaml.FullLoader)
        cryostat_file = self.config["wiring"]["cryostat"]
        # the path to the cryostat file will be relative to that of the
        # config file
        cfg_path = Path(config_file)
        cryo_path = cfg_path.parent / cryostat_file
        with open(cryo_path) as yamlfile:
            self.cryostat = yaml.load(yamlfile, Loader=yaml.FullLoader)["cryostat"]
        self.ncols = len(self.config["wiring"]["columns"])
        self.usedrows = np.array(self.config["wiring"]["rs_sequence"])>=0
        self.polarity = self.config["wiring"]["fb_polarity"]
        assert np.abs(self.polarity)==1, "polarity must be 1 or -1"


    def sequence_num_to_row_select(self, seq_num):
        """
        for consistency, this will always return a 2-tuple
        if the mux setup is two-level-switched, it will be (row/pixel select, chip/cluster select)
        if it's not two-level-switched, it will be (row select, None)

        """

        rs_sequence = self.config["wiring"]["rs_sequence"]
        if "bad16_to_ps_map" in self.cryostat["crate"]:
            ps_sequence_map = self.cryostat["crate"]["bad16_to_ps_map"]
            ps_sequence_map[-1]=-1
            ps_sequence = [ps_sequence_map[badchan] for badchan in rs_sequence]
        else:
            ps_sequence = rs_sequence
        ps_sequence = np.array(ps_sequence)
        rs = ps_sequence[seq_num]

        if self.config["wiring"]["is_two_level"]:
            cs_bad16_sequence = self.config["wiring"]["cs_sequence"]
            if "bad16_to_cs_map" in self.cryostat["crate"]:
                cs_sequence_map = self.cryostat["crate"]["bad16_to_cs_map"]
                cs_sequence_map[-1]=-1
                cs_sequence = [cs_sequence_map[badchan] for badchan in cs_bad16_sequence] 
            else:
                cs_sequence = cs_bad16_sequence
            cs_sequence = np.array(cs_sequence)
            cs = cs_sequence[seq_num]
            
        else:
            cs = None
        return (rs,cs)
        
    def load_squid_1_bias_sweep(self, data_location,do_averaging=False):
        """
        Use this to load bias sweep files in "Carl's format" 
        This is the same for both the null sweep and the sq1b sweep.

        Averaging is an option, but in this case it doesn't seem to be worth it.
        In the line plots you only notice the difference if you look really closely,
        and it shouldn't affect the linear fits at all. It's also surprisingly expensive? 
        maybe 4x the time it takes to load the bias sweep (3 seconds off / 11 seconds on)
        """
        data = glob(str(Path(data_location)/"*"))
        files = sorted(data, key=natural_keys)
        conf_bias_ramp = self.config["sq1_bias_ramp"]["bias_ramp"]
        #print(files)
        bias_arr = np.linspace(conf_bias_ramp["start_dac"],conf_bias_ramp["stop_dac"],conf_bias_ramp["num_steps"])
        fb_max = []
        fb_min = []
        fb_avg = []
        for i,npzfile in enumerate(files):
            if "baselines.npz" in npzfile:
                continue # it's just the 0 bias data again
            # We sorted the files list, so i should index the bias too
            raw_data = np.load(npzfile)["fb"] 
            raw_data = self.polarity*raw_data
            # be aware that this also sets the polarity of the triangle, which probably isn't what you want.
            #it doesnt matter here but might in other cases

            # right now, all we need from the raw data is min/max/avg.
            # We can improve the stats later.
            # raw data has indices [column, row_sequence, time]
            ramp_row = self.config["shared_test_params"]["row_for_triangle_echo"]
            if do_averaging:
                aligned_data = align_single_ramp(raw_data,ramp_row)
                data = triangle_dwell_time_averaging(aligned_data, ramp_row)
            else:
                data = raw_data
            fb_max.append(np.max(data,axis=2))
            fb_min.append(np.min(data,axis=2))
            fb_avg.append(np.mean(data,axis=2))
        # returned arrays have index [bias_step_number, column, row_sequence] 
        return(bias_arr, np.array(fb_avg), np.array(fb_min), np.array(fb_max))

    def reduce_squid_1_bias_sweep(self, bias_arr, fb_avg, fb_min, fb_max):
        sq1b_series_r = np.array(self.cryostat["sq1_bias_series_resistance"])
        sq1b_dac_v = np.array(self.cryostat["sq1_bias_voltages"])
        sq1b_circuit = SquidBiasCircuit(r=sq1b_series_r, dac_volts=sq1b_dac_v)
        bias_tiled = np.broadcast_to(bias_arr, (self.ncols, len(bias_arr))).transpose([1,0])
        sq1_bias_i = sq1b_circuit.dac_to_i(bias_tiled)
        # this array now has index [bias_step_number, column] and units A
        # also sq1_bias_i is the current going through the shunt in parallel with the sq1 chip
        # plt.figure()
        # plt.plot(sq1_bias_i[:,1])
        ssafb_loc=self.config["wiring"]["ssa_fb"].lower()
        try:
            ssafb_dac_volts = np.array(self.cryostat["crate"][f"dfb_{ssafb_loc}_voltages"])
        except IndexError:
            print("Check your config files to ensure that your wiring/sq1_fb value is A or B")
            raise
        ssafb_circuit = SeriesArrayCircuit(
            m=self.cryostat["ssa_mratio"], 
            r=np.array(self.cryostat["ssa_fb_series_resistance"]),
            dac_volts=ssafb_dac_volts
        )

        fb_max = fb_max - fb_avg[0]
        fb_min = fb_min - fb_avg[0] 
        fb_max_i = ssafb_circuit.dac_to_i(fb_max.transpose([0,2,1])).transpose([0,2,1])
        fb_min_i = ssafb_circuit.dac_to_i(fb_min.transpose([0,2,1])).transpose([0,2,1])
        # The array needs to have the column index as its last index to multiply it by per-column
        # resistors. That's what the transpose is for. Immediately transpose it back to keep
        # consistency [bias_step_number, column, row_sequence]
        device_max_v = ((sq1_bias_i - fb_max_i.transpose([2,0,1])) * np.array(self.cryostat["sq1_shunts"])).transpose([1,2,0])
        device_min_v = ((sq1_bias_i - fb_min_i.transpose([2,0,1])) * np.array(self.cryostat["sq1_shunts"])).transpose([1,2,0])
        #This time we transpose the array so that we can subtract it from the bias array (which doesn't know about rows) 
        # so we make the row number the first index. Again we immediately transpose it back.
        return fb_max_i, device_max_v, fb_min_i, device_min_v, sq1_bias_i

    def analyze_squid_1_bias_sweep(
        self, 
        dev_max_i, 
        dev_max_v, 
        dev_min_i, 
        dev_min_v,
        rn_rs_rp_fit_points=(-16,-1), #  not used yet.
        ic_iterations=16, # TODO: allow specifying number of fit points, and then calculate overlapping regions to perform fits on
    ):
        """
        Load and reduce give us the IV curves in good units, now we can analyze the 
        curves to give us numbers like Ic and mod depth. Also necessary before resistances can be disentangled.
        """
        # sorry to change the names up, but dev and fb are kind of the same thing and I now want consistency. I can change the others later.
        # At some point scipy added an axis argument to linregress, so we can avoid some for loops

        dev_max_i = dev_max_i[:,:,self.usedrows]
        dev_max_v = dev_max_v[:,:,self.usedrows]
        dev_min_v = dev_min_v[:,:,self.usedrows]
        dev_min_i = dev_min_i[:,:,self.usedrows]
        icmax,icmin,rs_plus_rp=compute_ics(
            dev_max_i,
            dev_max_v,
            dev_min_i,
            dev_min_v,
            ic_iterations
        )
        rnrsrp_start, rnrsrp_end = rn_rs_rp_fit_points
        rnrsrp_fits = stats.linregress(dev_min_i[rnrsrp_start:rnrsrp_end], dev_min_v[rnrsrp_start:rnrsrp_end], axis=0)
        self.sq1_icmax = icmax
        self.sq1_icmin = icmin
        self.rs_plus_rp = rs_plus_rp
        self.rn_plus_rs_plus_rp = rnrsrp_fits.slope
        delta_i = dev_max_i-dev_min_i
        self.imod_max = np.max(delta_i, axis=0)
        return icmax,icmin, rs_plus_rp, rnrsrp_fits.slope 

    def analyze_sq1_null_sweep(
        self,
        dev_max_i, 
        dev_max_v, 
        dev_min_i, 
        dev_min_v
    ):
        # old code relied a lot on hardcoding which values in the sequence meant what.
        # Let's try to avoid that. 

        pass
        
    def determine_num_cells_in_series(self):
        # for the null sweep, we can determine how many cells are placed in series in any given configuration.
        # When a chip select is on, the number of cells in series is equal to the number of real states where that chip select is on
        # and vice versa.
        # though it turns out that this info was really only used in the "sanity check" plot
        pass

    def get_diagnostic_single_states(self):
        """
        Goes through the yaml files that were loaded at instantiation and returns a list of sequence 
        numbers corresponding to the "single states" where only a single chip/cluster select or row/pixel select is active
        Also makes sure that list is deduplicated (original diag state cringe config has several duplicate sequence elements)
        And returns the num
        """
        diagnostic_states = self.config["wiring"]["null_sweep"]
        # This list has length equal to the sequence length of the cringe configuration
        # and each element is a list of which bad16 line is active during that sequence element
        single_state_indices = []
        single_states_used = [] # for deduplication
        for i,state_vector in enumerate(diagnostic_states):
            if len(state_vector) == 1 and state_vector[0] not in single_states_used:
                single_state_indices.append(i)
                single_states_used.append(state_vector[0])
        return single_state_indices
                
    def get_diagnostic_all_states(self):
        """
        Goes through the yaml files that were loaded at instantiation and returns a list of sequence 
        numbers corresponding to the states where all PS are closed, all CS are closed, and all switches are closed.

        The name of this function should be read as getting the states that have "all" of something, as opposed 
        to reading it as getting "all diagnostic states"

        Returns a 4-tuple of state indices:
        (all cs open, all ps open, all open, all closed) (these are indices to the null_sweep sequence)
        """
        diagnostic_states = self.config["wiring"]["null_sweep"]
        # This list has length equal to the sequence length of the cringe configuration
        # and each element is a list of which bad16 line is active during that sequence element
        chip_selects = set(self.config["wiring"]["cs_sequence"]) - set([-1]) # I'm using chip and cluster interchangeably for the purpose of the code
        row_selects = set(self.config["wiring"]["rs_sequence"]) - set([-1])
        all_states_indices = [-1,-1,-1,-1] # (all cs open, all ps open, all open, all closed)
        for i,state_vector in enumerate(diagnostic_states):
            if set(state_vector) == chip_selects:
                # check if this is the all cs open state
                all_states_indices[0] = i
            
            if set(state_vector) == row_selects:
                all_states_indices[1] = i

            if set(state_vector) == row_selects.union(chip_selects):
                all_states_indices[2] = i

            if all_states_indices[3] == -1 and len(state_vector) == 0:
                # There are probably many "all off" states, so take the 1st one.
                # The original code took the 2nd one, but it shouldn't matter...
                all_states_indices[3] = i

        if -1 in all_states_indices:
            raise RuntimeError("Could not find all diagnostic states. Check the null_sweep array in your yaml file")
        return tuple(all_states_indices)

    def get_rpara_from_null_sweep(self, dev_max_i, dev_max_v, lin_fit_step_size=5):
        # r_para is the slope of the non-all-off states starting from v=i=0
        
        states = self.get_diagnostic_single_states()
        diagnostic_single_max_i = dev_max_i[:,:,states]
        diagnostic_single_max_v = dev_max_v[:,:,states]
        
        slopes, intercepts, npoints = greedy_linear_fit(diagnostic_single_max_i, diagnostic_single_max_v, lin_fit_step_size)
        self.rpara = slopes
        return slopes

    def calculate_switch_ics(
        self,
        dev_max_i, 
        dev_max_v, 
        dev_min_i, 
        dev_min_v,
        ic_iterations=16
    ):
        """
        Given the iv data for the null state sweep, compute the switch IC.
        Returns (ics_max, ics_min, rp_slope)
        where each element of the tuple is an array with dimensions [column, (cs open, ps open, all closed)]
        """
        states = self.get_diagnostic_all_states()
        states = (states[0],states[1],states[3])
        self.switch_ics = compute_ics(
            dev_max_i[:,:,states], 
            dev_max_v[:,:,states], 
            dev_min_i[:,:,states], 
            dev_min_v[:,:,states],
            ic_iterations
        )
        return self.switch_ics 

    def make_column_parameters_table(self):
        column_names = self.config["wiring"]["columns"]
        ic_sw_max, ic_sw_min, _ = self.switch_ics
        ic_sw_max *= 1e6
        ic_sw_min *= 1e6
        self.column_params_table = pd.DataFrame({
            "Column Index":list(range(len(column_names))),
            "Col":column_names,
            "CS Open Min (uA)":ic_sw_min[:,0], 
            "CS Open Max (uA)":ic_sw_max[:,0],
            "PS Open Min (uA)":ic_sw_min[:,1],
            "PS Open Max (uA)":ic_sw_max[:,1],
            "All Closed Min (uA)":ic_sw_min[:,2],
            "All Closed Max (uA)":ic_sw_max[:,2]
        })
        # todo: add statistics columns.
        return self.column_params_table
        
    def make_row_parameters_table(self):
        column_names = np.array(self.config["wiring"]["columns"])
        # strap in, folks, we're going to be doing a lot of fancy indexing.
        icmax_arr = self.sq1_icmax*1e6
        icmin_arr = self.sq1_icmin*1e6
        dimax_arr = self.imod_max*1e6
        rs_T=self.rs_plus_rp.T - np.median(self.rpara,axis=1) # should only be 1 rpara for each column
        self.rseries = rs_T.T
        self.rnormal = self.rn_plus_rs_plus_rp - self.rs_plus_rp
        arr_shape = icmax_arr.shape
        col,seq = np.mgrid[0:arr_shape[0],0:arr_shape[1]]
        # col and row are both arrays of shape arr_shape. The col array contains the column number of every element,
        # and the seq array contains the sequence index of every element.
        rs,cs = self.sequence_num_to_row_select(seq)
        self.row_params_table = pd.DataFrame({
            "Col":column_names[col.flatten()],
            "CS":cs.flatten(),
            "PS":rs.flatten(), # dangit, I've been calling it RS this whole time
            "Icmin (uA)":icmin_arr.flatten(),
            "Icmax (uA)":icmax_arr.flatten(),
            "dImax (uA)":dimax_arr.flatten(),
            "Rs (Ohms)":self.rseries.flatten(),
            "Rn (Ohms)":self.rnormal.flatten(),
            "BR (uOhm/mOhm)":self.shunt_bypass_ratio.flatten()*1e3
        })
        return self.row_params_table
        
    def load_detector_bias_sweep(self,data_location):
        """
        I don't yet know whether this will end up being the same as the
        corresponding ramp for the input ramp test that is performed on 
        chips that don't have integrated interface circuits
        It probably will be.
        """
        data = np.load(Path(data_location)/"data.npz")["data"] * self.polarity
        triangle_row = self.config["shared_test_params"]["row_for_triangle_echo"]
        data[:,triangle_row] *= self.polarity # reset polarity of the triangle row (or do nothing if polarity is 1)
        return data



    def reduce_detector_bias_sweep(self, data,do_averaging=True):
        """
        I don't yet know whether this will end up being the same as the
        corresponding ramp for the input ramp test that is performed on 
        chips that don't have integrated interface circuits.
        If all I'm doing is converting the data from DAC to current, it should be.
        Wait, maybe not. I think in the sumo1 cryostat we had been servoing on the series array
        still when taking input ramp data.
        """
        
        # servoing on sq1 for db sweep. This is not always the case, and will need updated for sumo1. Or we change sumo1 to servo on sq1. shrug.
        assert self.config["input_ramp"]["servo_on"]=="sq1", "need code update to handle ssa-servoed input ramps"
        sq1fb_loc=self.config["wiring"]["sq1_fb"].lower()
        try:
            sq1fb_dac_volts = np.array(self.cryostat["crate"][f"dfb_{sq1fb_loc}_voltages"])
        except IndexError:
            print("Check your config files to ensure that your wiring/sq1_fb value is A or B")
            raise
        
        sq1fb_circuit=SquidFeedbackCircuit(
            m=self.config["chip_info"]["sq1_min"]/self.config["chip_info"]["sq1_mfb"],
            r=np.array(self.cryostat["sq1_fb_series_resistance"]),
            dac_volts=np.array(sq1fb_dac_volts)
        )
        db_circuit = InputCircuit(
            r=np.array(self.cryostat["db_series_resistance"]),
            dac_volts=np.array(self.cryostat["crate"]["db_voltages"])
        )
        triangle_row = self.config["shared_test_params"]["row_for_triangle_echo"]
        aligned_data=align_single_ramp(data, triangle_row)
        if do_averaging:
            averaged_data = triangle_dwell_time_averaging(aligned_data,triangle_row)
        else:
            averaged_data = aligned_data
        # now we know that aligned_data[:,:,0] has triangle=0
        # depending on the value of dwell there could be more.
        # or we could do it carl's way
        #zero_point_indices = aligned_data[0,triangle_row]==0
        #zero_point = np.mean(aligned_data[:,:,zero_point_indices],axis=2)
        # that wins us like 0.8 dac units. As Hannes would say, if your experiment relies
        # on 0.8 dac units, you've designed your experiment wrong.
        shifted_data = (averaged_data.transpose(2,0,1) - averaged_data[:,:,0]).transpose(1,2,0)
        #shifted_data = (aligned_data.transpose(2,0,1) - zero_point).transpose(1,2,0)
        scaled_data = sq1fb_circuit.dac_to_i(shifted_data.transpose(1,2,0)).transpose(2,0,1)
        # Keep pulling the trick where you transpose the data so that its last dimension matches the 
        # dimension of whatever you want to multiply by, which is column-wise resistors in this case
        scaled_triangle = db_circuit.dac_to_i(shifted_data[:,triangle_row].T).T # (.T is the same as transpose(1,0)
        # unfortunately the triangle row in scaled_data now contains junk (an incorrectly scaled triangle)
        # let's fix this to prevent confusion
        scaled_data[:,triangle_row] = scaled_triangle
        return scaled_data, scaled_triangle

    def analyze_db_sweep_sq1_servo(self, data, triangle):
        """
        If you're analyzing an input ramp data set that servoed on SQ1, use
        this function. If you servoed on the SSA, we'd need a different function.
        """
        data = data[:,self.usedrows]
        # since we servoed on sq1, there should be a simple linear response between
        # the triangle and the data. The meaning of that line will be different on 
        # different devices, however. For now we're assuming you have a bypass resistor
        # and output the slope of these lines as the ratio of your shunt/bypass resistance

        # The triangle has shape [columns, time], and to do an efficient linear fit we can 
        # instead broadcast it to shape [columns, rows, time]. But broadcast_to alwas puts existing
        # dimensions last, so we need to broadcast it to [rows,columns,time] first and then transpose
        bcast_arg = [data.shape[1], data.shape[0], data.shape[2]]
        data_shaped_triangle = np.broadcast_to(triangle,bcast_arg).transpose(1,0,2)
        result = stats.linregress(data_shaped_triangle, data, axis=2)
        self.shunt_bypass_ratio = result.slope
        return result

    def load_1d_pscs_sweep(self,data_location):
        return self.load_detector_bias_sweep(data_location)
        # By happy coincidence, this ends up doing exactly what I wanted already.

    def reduce_1d_pscs_sweep(self,data,do_averaging=True):
        # servoing on ssa
        # Triangle on badcard
        ssafb_loc=self.config["wiring"]["ssa_fb"].lower()
        try:
            ssafb_dac_volts = np.array(self.cryostat["crate"][f"dfb_{ssafb_loc}_voltages"])
        except IndexError:
            print("Check your config files to ensure that your wiring/ssa_fb value is A or B")
            raise
        ssafb_circuit = SeriesArrayCircuit(
            m=self.cryostat["ssa_mratio"], 
            r=np.array(self.cryostat["ssa_fb_series_resistance"]),
            dac_volts=ssafb_dac_volts
        )
        pscs_circuit = RowSelectCircuit(
            r=np.median(np.array(self.cryostat["fas_series_resistance"])), 
            # we have to assume that PS current === CS current, which precludes
            # having nice calibrations. If you want good calibration, you need to do the 2d sweep.
            # I guess we could also do averages of PAIRS of PS and CS, but I don't know how much that would gain us.
            # I don't think it would be worth the effort.
            dac_volts = np.median(np.array(self.cryostat["crate"]["bad16_voltages"]))
        )
        # from here on out this is almost just copy/pasted from reduce_detector_bias_sweep
        triangle_row = self.config["shared_test_params"]["row_for_triangle_echo"]
        aligned_data = align_single_ramp(data,triangle_row)
        if do_averaging:
            averaged_data = triangle_dwell_time_averaging(aligned_data,triangle_row)
        else:
            averaged_data = aligned_data
        shifted_data = (averaged_data.transpose(2,0,1) - averaged_data[:,:,0]).transpose(1,2,0)
        scaled_data = ssafb_circuit.dac_to_i(shifted_data.transpose(1,2,0)).transpose(2,0,1)
        scaled_triangle = pscs_circuit.dac_to_i(shifted_data[:,triangle_row].T).T
        scaled_data[:,triangle_row] = scaled_triangle
        return scaled_data, scaled_triangle