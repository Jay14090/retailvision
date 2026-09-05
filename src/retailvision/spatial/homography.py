"""Image plane to floor plane mapping. Implemented in Phase 06.

The transform is estimated from four or more correspondences between image pixels
and floor-plan coordinates, configured per camera — never hard-coded. RANSAC is
used so a single mis-clicked correspondence degrades the fit instead of ruining
it.

The point mapped is the **bottom-centre of the bounding box**
(`Detection.foot_point`), as the closest available proxy for where the person
meets the floor. This is an approximation and it fails predictably: when feet are
occluded or the person is cut off by the frame edge, the box bottom is not the
floor contact point and the mapped position is wrong. Phase 06 must surface that
rather than hide it.

Bear in mind for Phase 21: positional error here has no ground truth. Measuring
it needs surveyed floor coordinates in metres that no public benchmark supplies
and that Phase 02 does not commit to obtaining, so under D-008 this may remain
permanently NOT EVALUATED. That is a documented limitation, not an oversight.
"""

from __future__ import annotations

__all__: list[str] = []
