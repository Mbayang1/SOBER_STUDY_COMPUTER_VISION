ANNOTATION RULES (fixed before labelling)

Labels (all polygons; may be drawn with the line tool and converted via 14_normalise_labels.py)
  face           polygon (20-60 vertices) around the visible face skin
  eye_left_img   polygon around the eye region on the LEFT side of the image
  eye_right_img  polygon around the eye region on the RIGHT side of the image
  nose           polygon around the nose region
  mouth          polygon around the mouth region

Face polygon
  - Trace the anatomical face contour, NOT a temperature boundary.
  - Top edge: hairline; if hair covers the forehead, trace the visible skin edge.
  - Sides: along the cheeks; exclude ears and hair.
  - Bottom: chin line; exclude the neck.
  - Glasses: ignore them, trace the contour as if they were not there.
  - If the face is cut by the image edge, trace to the edge.

Flags (tick all that apply): glasses, hair_on_forehead, partially_cropped,
not_frontal, uncertain.

Procedure
  - Do NOT open private/annotation_key.csv and do NOT look at any automatic mask
    before finishing all images.
  - Label in sessions of at most 20 images.
  - Images are scaled x4; the converter divides coordinates by 4.
  - Do not delete images. If an image is unusable, tick 'uncertain' and still
    label your best guess.
