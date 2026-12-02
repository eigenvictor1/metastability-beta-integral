"""Numerical placement checks; no figure files are generated."""
import numpy as np

from higgsflow.output.plots import (
    _contour_label_rotation,
    _contour_label_spots,
    _gap,
)


def horizontal(level, y, left=0.1, right=0.9):
    return level, [np.array([[left, y], [right, y]])]


def test_shift_whole_group_to_reach_short_contour():
    # Only a narrow column reaches the short contour: the whole group moves there.
    lines = [horizontal(1, 0.25), horizontal(2, 0.4), horizontal(3, 0.55),
             horizontal(4, 0.72, 0.162, 0.168)]
    spots = _contour_label_spots(lines, [], 0.04)
    assert len(spots) == 4
    assert np.ptp([p[0] for p in spots.values()]) < 1e-3
    assert 0.162 <= spots[4][0] <= 0.168


def test_every_contour_labelled_when_no_straight_path_reaches_all():
    lines = [horizontal(1, 0.2), horizontal(2, 0.35), horizontal(3, 0.5),
             horizontal(4, 0.65, 0.12, 0.18), horizontal(5, 0.8, 0.3, 0.36)]
    spots = _contour_label_spots(lines, [], 0.04)
    assert len(spots) == 5
    for level, point in spots.items():
        assert _gap(point, [p for lvl, p in spots.items() if lvl != level]) > 1


def test_group_shift_preserves_clearance_from_existing_and_new_labels():
    lines = [horizontal(1, 0.3), horizontal(2, 0.34), horizontal(3, 0.6)]
    placed = [np.array([0.5, 0.6])]
    spots = _contour_label_spots(lines, placed, 0.04)
    assert len(spots) == 3
    for level, point in spots.items():
        others = placed + [p for other, p in spots.items() if other != level]
        assert _gap(point, others) > 1
        assert np.all((point > 0.04) & (point < 0.96))
        assert abs(point[1] - dict((lvl, segs[0][0, 1]) for lvl, segs in lines)[level]) < 1e-12


def test_no_placeable_contours():
    assert _contour_label_spots([], [], 0.04) == {}
    assert _contour_label_spots([horizontal(1, 0.99)], [], 0.04) == {}


def bend_cost(spots):
    points = np.array([spots[level] for level in sorted(spots)])
    steps = np.diff(points, axis=0)
    directions = steps / np.linalg.norm(steps, axis=1)[:, None]
    return np.sum(np.diff(directions, axis=0) ** 2)


def test_joint_smooth_path_moves_middle_labels_instead_of_leaving_an_outlier():
    lines = [horizontal(1, 0.85, 0.12, 0.22), horizontal(2, 0.7), horizontal(3, 0.55),
             horizontal(4, 0.4), horizontal(5, 0.25), horizontal(6, 0.1, 0.65, 0.75)]
    spots = _contour_label_spots(lines, [], 0.04)
    assert len(spots) == 6
    assert bend_cost(spots) < 0.01
    # The four freely movable labels must follow the smooth diagonal between the
    # two short end contours, rather than staying in a column and jumping sideways.
    points = np.array([spots[level] for level in sorted(spots)])
    slope, intercept = np.polyfit(points[:, 1], points[:, 0], 1)
    assert np.max(np.abs(points[:, 0] - slope * points[:, 1] - intercept)) < 0.005
    for level, segs in lines:
        assert abs(spots[level][1] - segs[0][0, 1]) < 1e-12


def test_smooth_path_keeps_labels_on_disconnected_contour_components():
    lines = [horizontal(1, 0.8, 0.1, 0.3),
             (2, [np.array([[0.1, 0.5], [0.2, 0.5]]),
                  np.array([[0.8, 0.5], [0.9, 0.5]])]),
             horizontal(3, 0.2, 0.7, 0.9)]
    spots = _contour_label_spots(lines, [], 0.04)
    assert len(spots) == 3
    assert spots[2][0] <= 0.2 or spots[2][0] >= 0.8


def test_cramped_boundary_contour_does_not_prevent_smoothing_other_labels():
    lines = [horizontal(1, 0.8, 0.1, 0.2), horizontal(2, 0.6), horizontal(3, 0.4),
             horizontal(4, 0.2, 0.7, 0.79), horizontal(5, 0.199, 0.7, 0.79)]
    spots = _contour_label_spots(lines, [], 0.04)
    # The two bottom contours are too close for both numbers inside their tiny spans.
    # Keep every feasible inline label and still smooth that group's path.
    assert len(spots) == 4
    assert bend_cost(spots) < 0.01
    for level, point in spots.items():
        assert _gap(point, [p for lvl, p in spots.items() if lvl != level]) > 1


def test_prefer_vertical_label_path_over_shorter_diagonal_crossing():
    # On parallel sloping contours, the shortest crossing is diagonal. Prefer a
    # nearly vertical sequence of labels while keeping it smooth and on the lines.
    offsets = np.linspace(0.0, 0.6, 5)
    lines = [(i, [np.array([[0.1, 0.06 + offset], [0.9, 0.54 + offset]])])
             for i, offset in enumerate(offsets)]
    spots = _contour_label_spots(lines, [], 0.04)
    points = np.array([spots[level] for level in sorted(spots)])
    assert len(points) == 5
    assert np.ptp(points[:, 0]) < 0.025
    assert bend_cost(spots) < 0.005
    for level, point in spots.items():
        assert abs(point[1] - 0.6 * point[0] - offsets[level]) < 1e-10
        assert _gap(point, [p for lvl, p in spots.items() if lvl != level]) > 1


def test_steep_contours_still_get_their_number_on_the_line():
    # numbers are upright and on their own line whatever its slope (never a pointer)
    for angle in (40.1, 60, 90):
        direction = np.array([np.cos(np.radians(angle)), np.sin(np.radians(angle))]) * 0.5
        lines = [(1, [np.array([[0.2, 0.2], np.array([0.2, 0.2]) + direction])])]
        assert len(_contour_label_spots(lines, [], 0.04)) == 1


def test_tilt_constraint_uses_display_aspect_ratio():
    line = [(1, [np.array([[0.1, 0.1], [0.8, 0.5]])])]
    rotation = _contour_label_rotation(line, scale=(1, 2))
    assert abs(rotation(1, np.array([0.45, 0.3]))) > 40
    assert len(_contour_label_spots(line, [], 0.04, rotation)) == 1
    assert len(_contour_label_spots(line, [], 0.04)) == 1


def test_optimizer_chooses_shallow_parts_of_curved_contours():
    lines = [(level, [np.array([[0.1, 0.1 + offset], [0.2, 0.45 + offset], [0.9, 0.5 + offset]])])
             for level, offset in enumerate((0, 0.15, 0.3))]
    rotation = _contour_label_rotation(lines)
    spots = _contour_label_spots(lines, [], 0.04, rotation)
    assert len(spots) == 3


def test_numbers_on_vertical_contours_are_upright_on_their_lines():
    from higgsflow.output import plots

    fig = plots.plt.figure(figsize=(4, 4))
    ax = fig.add_axes((0.15, 0.15, 0.75, 0.75))
    x, y = np.meshgrid(np.linspace(0, 1, 20), np.linspace(0, 1, 20))
    contours = ax.contour(x, y, x, levels=[0.25, 0.5, 0.75])
    original = [path.vertices.copy() for path in contours.get_paths()]
    predictor = plots._contour_label_rotation
    try:
        # Simulate a prediction error: the final rendering must still reject 90° text.
        plots._contour_label_rotation = lambda *args, **kwargs: lambda level, point: 0.0
        plots._label_contours(ax, contours)
        fig.canvas.draw()
        labels = list(getattr(contours, "labelTexts", []))
        assert len(labels) == 3 and not [t for t in ax.texts if t not in labels]   # no callouts
        assert all(t.get_rotation() == 0 for t in labels)
    finally:
        plots._contour_label_rotation = predictor
        plots.plt.close(fig)


def test_lambda_box_is_contained_when_inline_label_would_cross_frame():
    from higgsflow.output import plots

    fig = plots.plt.figure(figsize=(3, 2))
    ax = fig.add_axes((0.15, 0.2, 0.75, 0.7))
    x, y = np.meshgrid(np.linspace(0, 1, 20), np.linspace(0, 1, 20))
    contours = ax.contour(x, y, y, levels=[0.5])
    original = contours.get_paths()[0].vertices.copy()
    try:
        plots._label_line(ax, contours, r'$\lambda(\mu_S) \geq -0.06$', [], box=(1, 1, 1, 0.55))
        fig.canvas.draw()
        assert len(ax.texts) == 1
        assert plots._label_box_inside(ax, ax.texts[0])
        # A callout must restore the contour where the rejected inline label cut it.
        np.testing.assert_array_equal(original, contours.get_paths()[0].vertices)
    finally:
        plots.plt.close(fig)


def test_full_white_box_stays_inside_all_four_frame_corners():
    from higgsflow.output import plots

    fig = plots.plt.figure(figsize=(4, 3))
    ax = fig.add_axes((0.15, 0.15, 0.75, 0.75))
    try:
        for corner in ((0.01, 0.01), (0.99, 0.01), (0.01, 0.99), (0.99, 0.99)):
            label = ax.annotate(r'$\lambda(\mu_S) \geq -0.06$', corner, xycoords='axes fraction',
                                xytext=corner, textcoords='axes fraction', ha='center', va='center',
                                fontsize=12, bbox=dict(boxstyle='square,pad=0.25', fc='white', alpha=0.55))
            plots._contain_label_box(ax, label)
            fig.canvas.draw()
            assert plots._label_box_inside(ax, label)
            label.remove()
    finally:
        plots.plt.close(fig)
