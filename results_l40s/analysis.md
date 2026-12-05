
## split: test

| model | strict acc | lenient acc | answered | acc when answered | median chars (unanswered) |
|---|---|---|---|---|---|
| base | 0.654 | 0.682 | 0.738 | 0.886 | 968 |
| base_1024 | 0.746 | 0.748 | 0.902 | 0.827 | 4349 |
| grpo | 0.798 | 0.798 | 1.000 | 0.798 | - |
| dpo | 0.744 | 0.748 | 0.948 | 0.785 | 1031 |

per kind, strict (lenient):

| kind | n | base | base_1024 | grpo | dpo |
|---|---|---|---|---|---|
| count | 89 | 0.97 (0.97) | 0.99 (0.99) | 1.00 (1.00) | 1.00 (1.00) |
| edge | 58 | 0.02 (0.02) | 0.10 (0.10) | 0.00 (0.00) | 0.02 (0.02) |
| hole_max | 67 | 0.79 (0.87) | 0.99 (0.99) | 1.00 (1.00) | 1.00 (1.00) |
| hole_min | 58 | 0.72 (0.83) | 1.00 (1.00) | 1.00 (1.00) | 1.00 (1.00) |
| pitch | 78 | 0.06 (0.09) | 0.18 (0.19) | 0.45 (0.45) | 0.09 (0.12) |
| thickness_max | 84 | 1.00 (1.00) | 1.00 (1.00) | 1.00 (1.00) | 1.00 (1.00) |
| width | 66 | 0.85 (0.86) | 0.86 (0.86) | 1.00 (1.00) | 1.00 (1.00) |

paired exact McNemar (strict):

- base vs base_1024: only base right 0, only base_1024 right 46, p = 2.8e-14
- base vs grpo: only base right 1, only grpo right 73, p = 7.9e-21
- base vs dpo: only base right 4, only dpo right 49, p = 7.1e-11
- base_1024 vs grpo: only base_1024 right 8, only grpo right 34, p = 6.9e-05
- base_1024 vs dpo: only base_1024 right 17, only dpo right 16, p = 1
- grpo vs dpo: only grpo right 30, only dpo right 3, p = 1.4e-06

[test base edge] answer=15.0  output:  first hole is given by the dimension labeled "23.5" on the drawing. This dimension is measured from the left edge of the plate to the center of the first hole. 3. The first hole is located at the center of the plate, so the distance from the left edge to the nearest point on the first hole is half of the 23.5 mm dimension. 4. Therefore, the distance is 23.5 / 2 = 11.75 mm.  <answer>11.75</answer>

[test base edge] answer=11.0  output: xt "2X DIA 9 ±0.15" which means the diameter is 9 mm. 4. The center of the first hole is located at a distance of 15.5 mm from the left edge of the plate. 5. The nearest point on the first hole is the center of the hole, which is 15.5 mm from the left edge. 6. The diameter of the hole is 9 mm, so the radius is 4.5 mm. 7. The distance from the left edge to the nearest point on the first hole is the

[test base_1024 edge] answer=15.0  output:  first hole is given by the dimension labeled "23.5" on the drawing. This dimension is measured from the left edge of the plate to the center of the first hole. 3. The first hole is located at the center of the plate, so the distance from the left edge to the nearest point on the first hole is half of the 23.5 mm dimension. 4. Therefore, the distance is 23.5 / 2 = 11.75 mm.  <answer>11.75</answer>

[test base_1024 edge] answer=11.0  output: le is the center of the hole, which is 15.5 mm from the left edge. 6. The diameter of the hole is 9 mm, so the radius is 4.5 mm. 7. The distance from the left edge to the nearest point on the first hole is the distance from the left edge to the center of the hole, which is 15.5 mm.  Therefore, the distance from the left edge to the nearest point on the first hole is 15.5 mm.  <answer>15.5</answer>

[test grpo edge] answer=15.0  output: 1. The drawing shows a plate with two holes on opposite sides. 2. The distance from the left edge to the nearest point on the first hole is indicated by the dimension labeled "23.5". 3. This dimension is measured from the left edge of the plate to the center of the left hole.  <answer>23.5</answer>

[test grpo edge] answer=11.0  output: 1. The drawing shows a rectangular plate with two holes. 2. The distance from the left edge to the nearest point on the first hole is indicated by the dimension labeled "15.5". 3. This dimension is measured from the left edge of the plate to the center of the left hole. 4. Therefore, the distance from the left edge to the nearest point on the first hole is 15.5 mm.  <answer>15.5</answer>

[test dpo edge] answer=15.0  output: eft side of the plate, and the distance from the left edge to the center of the first hole is 23.5 mm. 3. The first hole is circular, and the distance from the left edge to the nearest point on the hole is the distance from the left edge to the center of the hole, which is 23.5 mm.  Therefore, the distance from the left edge to the nearest point on the first hole is 23.5 mm.  <answer>23.5</answer>

[test dpo edge] answer=11.0  output: 1. The drawing shows a rectangular plate with two holes. 2. The distance from the left edge to the nearest point on the first hole is indicated by the dimension labeled 15.5 mm. 3. This dimension is measured from the left edge of the plate to the center of the left hole. 4. Therefore, the distance from the left edge to the nearest point on the first hole is 15.5 mm.  <answer>15.5</answer>

[test base pitch] answer=162.0  output: s that the plate has a width of 199.5 mm, and the holes are spaced at 18.75 mm apart. 4. The total width of the plate is 199.5 mm, and the distance between the first and last hole is 18.75 mm. 5. The total width of the plate is 199.5 mm, and the distance between the first and last hole is 18.75 mm. 6. The total width of the plate is 199.5 mm, and the distance between the first and last hole is 18.

[test base pitch] answer=133.0  output: ole. 6. The dimension labeled "133 TYP" is the total length of the plate, which is 173 mm. 7. The dimension labeled "20" is the distance from the left edge of the plate to the first hole. 8. The dimension labeled "133 TYP" is the total length of the plate, which is 173 mm. 9. The dimension labeled "20" is the distance from the left edge of the plate to the first hole. 10. The dimension labeled "13

[test base_1024 pitch] answer=162.0  output: een the first and last hole is 18.75 mm. 25. The total width of the plate is 199.5 mm, and the distance between the first and last hole is 18.75 mm. 26. The total width of the plate is 199.5 mm, and the distance between the first and last hole is 18.75 mm. 27. The total width of the plate is 199.5 mm, and the distance between the first and last hole is 18.75 mm. 28. The total width of the plate is

[test base_1024 pitch] answer=133.0  output: the total length of the plate, which is 173 mm. 35. The dimension labeled "20" is the distance from the left edge of the plate to the first hole. 36. The dimension labeled "133 TYP" is the total length of the plate, which is 173 mm. 37. The dimension labeled "20" is the distance from the left edge of the plate to the first hole. 38. The dimension labeled "133 TYP" is the total length of the plate,

[test grpo pitch] answer=162.0  output: etween the third and last hole. 3. The total length of the plate is 199.5 mm. 4. The distance between the first and second hole is 18.75 mm. 5. The distance between the second and third hole is 18.75 mm. 6. The distance between the third and last hole is 18.75 mm. 7. The centre distance between the first and last hole is 199.5 mm - 18.75 mm - 18.75 mm - 18.75 mm = 151.5 mm.  <answer>151.5</answer>

[test grpo pitch] answer=133.0  output: 1. The drawing shows a plate with two holes. 2. The distance between the two holes is indicated by a dimension line labeled "20". 3. This dimension is the center-to-center distance between the two holes. 4. The first hole is on the left, and the last hole is on the right. 5. Therefore, the center distance between the first and last hole is 20 mm.  <answer>20</answer>

[test dpo pitch] answer=162.0  output: een the third and fourth hole is 18.75 mm.  Step 4: Calculate the center distance between the first and last hole. - The center distance is the distance from the first hole to the last hole. - Since the holes are equally spaced, the center distance is the total length minus the spacing between the first and last hole. - The total length is 199.5 mm, and the spacing between the holes is 18.75 mm. -

[test dpo pitch] answer=133.0  output: 1. The drawing shows a rectangular plate with two circular holes. 2. The distance between the two holes is indicated by the dimension labeled "20" on the drawing. 3. This dimension is the center-to-center distance between the two holes. 4. Therefore, the centre distance between the first and last hole is 20 mm.  <answer>20</answer>

## split: hard

| model | strict acc | lenient acc | answered | acc when answered | median chars (unanswered) |
|---|---|---|---|---|---|
| base | 0.328 | 0.384 | 0.448 | 0.732 | 939 |
| base_1024 | 0.510 | 0.516 | 0.772 | 0.661 | 3918 |
| grpo | 0.662 | 0.662 | 0.992 | 0.667 | 845 |
| dpo | 0.584 | 0.586 | 0.932 | 0.627 | 1042 |

per kind, strict (lenient):

| kind | n | base | base_1024 | grpo | dpo |
|---|---|---|---|---|---|
| count | 63 | 0.56 (0.60) | 0.68 (0.70) | 0.92 (0.92) | 0.78 (0.78) |
| edge | 77 | 0.00 (0.00) | 0.00 (0.00) | 0.00 (0.00) | 0.00 (0.00) |
| hole_max | 75 | 0.07 (0.20) | 0.61 (0.63) | 0.83 (0.83) | 0.71 (0.71) |
| hole_min | 76 | 0.04 (0.21) | 0.54 (0.55) | 0.92 (0.92) | 0.83 (0.83) |
| pitch | 81 | 0.01 (0.04) | 0.06 (0.06) | 0.20 (0.20) | 0.04 (0.05) |
| thickness_max | 73 | 0.96 (0.96) | 0.96 (0.96) | 0.96 (0.96) | 0.95 (0.95) |
| width | 55 | 0.91 (0.91) | 0.91 (0.91) | 1.00 (1.00) | 1.00 (1.00) |

paired exact McNemar (strict):

- base vs base_1024: only base right 0, only base_1024 right 91, p = 8.1e-28
- base vs grpo: only base right 2, only grpo right 169, p = 9.8e-48
- base vs dpo: only base right 7, only dpo right 135, p = 7.5e-32
- base_1024 vs grpo: only base_1024 right 16, only grpo right 92, p = 3.8e-14
- base_1024 vs dpo: only base_1024 right 33, only dpo right 70, p = 0.00034
- grpo vs dpo: only grpo right 49, only dpo right 10, p = 2.7e-07

[hard base edge] answer=10.0  output:  19.25 mm, as shown by the dimension labeled "19.25" on the drawing. 3. The first hole is centered horizontally on the plate, so the distance from the left edge to the nearest point on the first hole is the distance from the left edge to the center of the hole, which is 19.25 mm.  Therefore, the distance from the left edge to the nearest point on the first hole is 19.25 mm.  <answer>19.25</answer>

[hard base edge] answer=13.0  output: e is the leftmost one. 5. The distance from the left edge of the plate to the leftmost hole is half the distance between the centers of the holes, because the holes are equally spaced. 6. The distance from the left edge to the first hole is half of 20.25 mm, which is 10.125 mm.  Therefore, the distance from the left edge to the nearest point on the first hole is 10.125 mm.  <answer>10.125</answer>

[hard base_1024 edge] answer=10.0  output:  19.25 mm, as shown by the dimension labeled "19.25" on the drawing. 3. The first hole is centered horizontally on the plate, so the distance from the left edge to the nearest point on the first hole is the distance from the left edge to the center of the hole, which is 19.25 mm.  Therefore, the distance from the left edge to the nearest point on the first hole is 19.25 mm.  <answer>19.25</answer>

[hard base_1024 edge] answer=13.0  output: e is the leftmost one. 5. The distance from the left edge of the plate to the leftmost hole is half the distance between the centers of the holes, because the holes are equally spaced. 6. The distance from the left edge to the first hole is half of 20.25 mm, which is 10.125 mm.  Therefore, the distance from the left edge to the nearest point on the first hole is 10.125 mm.  <answer>10.125</answer>

[hard grpo edge] answer=10.0  output: 1. The drawing shows a plate with three holes. 2. The distance from the left edge to the nearest point on the first hole is indicated by the dimension labeled "19.25". 3. This dimension is measured from the left edge of the plate to the center of the first hole. 4. Therefore, the distance from the left edge to the nearest point on the first hole is 19.25 mm.  <answer>19.25</answer>

[hard grpo edge] answer=13.0  output: 1. The drawing shows a rectangular plate with four holes. 2. The distance from the left edge to the nearest point on the first hole is indicated by the dimension labeled "20.25". 3. This dimension is measured from the left edge of the plate to the center of the first hole.  <answer>20.25</answer>

[hard dpo edge] answer=10.0  output: is 19.25 mm, as shown by the dimension labeled "19.25". 3. The first hole is positioned at the left edge of the plate, so the distance from the left edge to the nearest point on the first hole is simply the distance from the left edge to the center of the hole, which is 19.25 mm.  Therefore, the distance from the left edge to the nearest point on the first hole is 19.25 mm.  <answer>19.25</answer>

[hard dpo edge] answer=13.0  output: est point on the first hole, we need to look at the drawing:  1. The plate is 237 mm wide, and the holes are spaced 65.5 mm apart. 2. The first hole is located at the left side of the plate. 3. The distance from the left edge to the first hole is 0 mm, since the hole is at the left edge.  Therefore, the distance from the left edge to the nearest point on the first hole is 0 mm.  <answer>0</answer>

[hard base pitch] answer=46.5  output:  third hole, and third and last hole. 4. The distance between the first and second hole is 16.25 mm. 5. The distance between the second and third hole is 16.25 mm. 6. The distance between the third and fourth hole is 16.25 mm. 7. The total distance between the first and last hole is 4 × 16.25 mm = 65 mm.  Therefore, the centre distance between the first and last hole is 65 mm.  <answer>65</answer>

[hard base pitch] answer=208.0  output: of the plate minus the distance between the first and last hole, which is the same as the width of the plate minus the distance between the first and last hole.  The distance between the first and last hole is the total width of the plate minus the distance between the first and last hole, which is the same as the width of the plate minus the distance between the first and last hole.  The distance

[hard base_1024 pitch] answer=46.5  output:  third hole, and third and last hole. 4. The distance between the first and second hole is 16.25 mm. 5. The distance between the second and third hole is 16.25 mm. 6. The distance between the third and fourth hole is 16.25 mm. 7. The total distance between the first and last hole is 4 × 16.25 mm = 65 mm.  Therefore, the centre distance between the first and last hole is 65 mm.  <answer>65</answer>

[hard base_1024 pitch] answer=208.0  output:  the distance between the first and last hole, which is the same as the width of the plate minus the distance between the first and last hole.  The distance between the first and last hole is the total width of the plate minus the distance between the first and last hole, which is the same as the width of the plate minus the distance between the first and last hole.  The distance between the first

[hard grpo pitch] answer=46.5  output: istance between the first and second hole is 16.25 mm. 5. The distance between the second and third hole is 16.25 mm. 6. The distance between the third and last hole is 16.25 mm. 7. The total center distance between the first and last hole is 79 mm - 16.25 mm - 16.25 mm - 16.25 mm = 79 mm - 48.5 mm = 30.5 mm. 8. The center distance between the first and last hole is 30.5 mm.  <answer>30.5</answer>

[hard grpo pitch] answer=187.5  output:  sum of the distances between each adjacent hole. 3. The total length of the plate is 230.5 mm. 4. The distance between the first and last hole is 230.5 mm minus the distance between the first and second hole, which is 21.5 mm. 5. The distance between the first and last hole is 230.5 mm minus 21.5 mm, which is 209 mm. 6. The distance between the first and last hole is 209 mm.  <answer>209</answer>

[hard dpo pitch] answer=46.5  output: y given. But the dimension "16.25" is the distance between the first and second hole, and the total length is 79 mm. The holes are equally spaced.  The total length of the plate is 79 mm, and there are 4 holes. The distance between the first and last hole is the total length minus the spacing between the holes.  But the spacing between the holes is not given directly. However, the dimension "16.25

[hard dpo pitch] answer=208.0  output: , and the holes are spaced at 14.25 mm intervals. 5. The first hole is at the left side, and the last hole is at the right side. 6. The total length of the plate is 236.5 mm, and the distance between the first and last hole is the full length of the plate. 7. The center distance between the first and last hole is the same as the total length of the plate, which is 236.5 mm.  <answer>236.5</answer>
