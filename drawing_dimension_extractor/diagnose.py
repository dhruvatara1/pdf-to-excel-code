import pymupdf

doc = pymupdf.open("sample_part.pdf")
page = doc[0]

print("--- ALL EXTRACTED DRAWINGS ---")
drawings = page.get_drawings()
print(f"Total drawings: {len(drawings)}")
for i, d in enumerate(drawings):
    print(f"Drawing {i+1} (type={d['type']}):")
    for item in d["items"]:
        if item[0] == "l":
            p1, p2 = item[1], item[2]
            print(f"  Line: ({p1.x:.1f}, {p1.y:.1f}) -> ({p2.x:.1f}, {p2.y:.1f})")
        elif item[0] == "re":
            r = item[1]
            print(f"  Rect: ({r.x0:.1f}, {r.y0:.1f}, {r.x1:.1f}, {r.y1:.1f})")
        else:
            print(f"  Other: {item}")
