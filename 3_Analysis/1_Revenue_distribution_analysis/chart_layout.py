import textwrap

def large_text_layout(fig, ax, legend_columns=4):
    title = ax.get_title()
    ax.set_title('')
    wrapped_title = title.replace(' (P', '\n(P') if ' (P' in title else textwrap.fill(title, width=55)
    heading = fig.suptitle(wrapped_title, fontsize=36,
                           x=.5, y=.975, va='top')
    legend = ax.get_legend()
    top = .86
    if legend is not None:
        handles, labels = ax.get_legend_handles_labels()
        legend.remove()
        fig.canvas.draw()
        renderer = fig.canvas.get_renderer()
        title_bottom = heading.get_window_extent(renderer).transformed(fig.transFigure.inverted()).y0
        legend = fig.legend(handles, labels, loc='upper center',
                            bbox_to_anchor=(.5, title_bottom - .025),
                            ncol=min(legend_columns, len(labels)), fontsize=36, frameon=False,
                            columnspacing=1., handlelength=1.5, handletextpad=.5)
        fig.canvas.draw()
        top = legend.get_window_extent(fig.canvas.get_renderer()).transformed(fig.transFigure.inverted()).y0 - .035
    fig.subplots_adjust(left=.13, right=.88, bottom=.15, top=top)
    ax.set_xlim(-.5, 47.5)

    for i, tick in enumerate(ax.xaxis.get_major_ticks()):
        tick.set_pad(10 if i % 2 == 0 else 54)
    ax.xaxis.labelpad = 65
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    if legend is not None:
        assert not heading.get_window_extent(renderer).overlaps(legend.get_window_extent(renderer)), 'Title overlaps legend.'
    ticks = [label.get_window_extent(renderer) for label in ax.get_xticklabels() if label.get_visible()]
    assert all(not a.overlaps(b) for i, a in enumerate(ticks) for b in ticks[i + 1:]), 'Hourly labels overlap.'
