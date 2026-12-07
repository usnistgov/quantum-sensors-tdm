"""
These routines should make it easier to plot squid mux diagnostic data.

It is up to the individual project to decide whether it's worthwhile to call these routines directly
or use them as templates for implementing their own plot code.

These functions are based on the 1x11/1x10 code since that's about the simplest it will ever get.

"""

import matplotlib
from matplotlib import pyplot as plt
from squidchar import analysis_2 as muxanalysis 
import numpy as np

"""
Helper routines that are convenient
"""

def get_colors(base_cmap="turbo", additional_color_squish=8, num_colors=11, reverse_order=False):
    """
    Make two sets of colors, each with num_colors values (usually 10 or 11)
    Each set of colors has num_colors similar colors to represent different rows
    One set contains blue shades to represent minimum values and the other contains
    shades of red to represent maximum values. 
    :param base_cmap: By default, to produce red and blue shades, we use the colormap "turbo"
        But if you want you can do something else. This function selects colors from opposite ends
        of the colormap though, so keep that in mind.
    :param additional_color_squish: This affects the size of the grid to use. Larger numbers will result
        in the returned colors being more similar within a set. The grid used will have size 2*num_colors+squish
    :param num_colors: how many colors in a set. 10 for 2ls muxes, 11 for normal fas muxes.
    """
    cmap = plt.get_cmap(base_cmap)
    squish_factor = 2*num_colors + additional_color_squish
    colors = cmap(np.linspace(0,1,squish_factor))
    if reverse_order:
        low_colors = colors[0:num_colors][::-1]
        hi_colors = colors[-num_colors:]
    else:
        low_colors = colors[0:num_colors]
        hi_colors = colors[-num_colors:][::-1]
    return low_colors, hi_colors

def googly_eyes(eyes_xy, eye_size, pupil_size, x_factor, y_factor):
    """
    completely unnecessary but can improve morale
    """
    plt.plot(eyes_xy[:,0],eyes_xy[:,1],'o',markersize=eye_size,color='w',markeredgecolor='k')
    rng = np.random.default_rng()
    r = rng.random(2)
    theta = rng.random(2)*2*np.pi
    translation = (r*np.sin(theta)*x_factor, r*np.cos(theta)*y_factor)
    pupils_xy = eyes_xy + np.array(translation).T
    plt.plot(pupils_xy[:,0],pupils_xy[:,1],'o',markersize=pupil_size,color='k')


def make_discrete_color_bar(
    ax,
    colors,
    labels
):
    """
    This is just annoying
    """
    ncolors = len(colors)
    cmap = matplotlib.colors.LinearSegmentedColormap.from_list("custom",colors,ncolors)
    norm = matplotlib.colors.BoundaryNorm(np.linspace(0,ncolors,ncolors+1),ncolors)

    colorizer = matplotlib.colorizer.Colorizer(norm=norm, cmap=cmap)
    cb = plt.colorbar(
        matplotlib.colorizer.ColorizingArtist(colorizer),
        cmap=cmap, 
        cax=ax, 
        norm=norm,
        spacing='proportional'
    )

    tick_locs = np.concatenate([np.arange(ncolors)+0.5,[ncolors]])
    cb.set_ticks(tick_locs, labels=labels + [""])
    return cb


"""
Demo plot functions
"""

def i_v_curve_plot(i_max, v_max, i_min, v_min):
    """
    Make a single IV curve plot. the 4 i and v parameters should be 2-d arrays with index [bias_step, row]
    If you had column data, please index the column before passing the arrays, e.g.
    i_v_curve_plot(i_max_data[:,2] ...

    Just like everywhere else, these data sets should be in volts.
    """
    nrows = i_max.shape[1]
    plt.figure()
    low_colors,hi_colors = get_colors(num_colors=nrows)
    for i in range(nrows):
        plt.plot(i_max*1e6, v_max*1e6, c=hi_colors[i])
        plt.plot(i_min*1e6, v_min*1e6, c=low_colors[i])
    plt.ylabel("SQ1 voltage [$\\mu$V]")
    plt.vlabel("SQ1 Current [$\\mu$A]")