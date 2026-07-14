import matplotlib.pyplot as plt
import matplotlib.patches as patches
import numpy as np

def create_sample_drawing(filename="sample_part.pdf"):
    # Set up the figure with standard drawing sheet proportions (A4 size approx. 11.69 x 8.27 in)
    fig, ax = plt.subplots(figsize=(11.69, 8.27), dpi=300)
    ax.set_aspect('equal')
    
    # Define bounds and hide default axes
    ax.set_xlim(-30, 130)
    ax.set_ylim(-30, 90)
    ax.axis('off')
    
    # 1. Draw Title Block (Standard engineering drawing border & table)
    # Outer border
    border = patches.Rectangle((-25, -25), 150, 110, linewidth=1.5, edgecolor='black', facecolor='none')
    ax.add_patch(border)
    
    # Title block container
    title_block = patches.Rectangle((45, -25), 80, 25, linewidth=1.2, edgecolor='black', facecolor='none')
    ax.add_patch(title_block)
    
    # Title block grid lines
    ax.plot([45, 125], [-12.5, -12.5], color='black', linewidth=1)
    ax.plot([85, 85], [-25, -12.5], color='black', linewidth=1)
    
    # Title block texts
    ax.text(47, -6, "PART NAME: STEPPED COUPLER", fontsize=10, fontweight='bold', va='center')
    ax.text(47, -18.75, "DRAWING NO: SC-2026-01", fontsize=8, va='center')
    ax.text(87, -18.75, "SCALE: 1:1   UNIT: mm", fontsize=8, va='center')
    
    # 2. Draw Part Outline (Stepped profile)
    # Vertices of the part:
    # (0,0) -> (100,0) -> (100,25) -> (70,25) -> (70,50) -> (30,50) -> (30,25) -> (0,25) -> cycle
    part_x = [0, 100, 100, 70, 70, 30, 30, 0, 0]
    part_y = [0, 0, 25, 25, 50, 50, 25, 25, 0]
    ax.plot(part_x, part_y, color='black', linewidth=2.5, label='Part Outline')
    
    # Draw a center hole
    hole = patches.Circle((50, 25), radius=7.5, linewidth=2, edgecolor='black', facecolor='none')
    ax.add_patch(hole)
    # Center lines for the hole
    ax.plot([35, 65], [25, 25], color='blue', linestyle='-.', linewidth=0.8)
    ax.plot([50, 50], [10, 40], color='blue', linestyle='-.', linewidth=0.8)
    
    # 3. Draw Extension Lines (Thin, light-weight lines extending to dimension lines)
    # Horizontal dimension extension lines (pointing down to y = -10)
    ax.plot([0, 0], [0, -13], color='gray', linestyle='--', linewidth=0.8)
    ax.plot([30, 30], [25, -13], color='gray', linestyle='--', linewidth=0.8)
    ax.plot([70, 70], [25, -13], color='gray', linestyle='--', linewidth=0.8)
    ax.plot([100, 100], [0, -13], color='gray', linestyle='--', linewidth=0.8)
    
    # Vertical dimension extension lines (pointing left to x = -10)
    ax.plot([0, -13], [0, 0], color='gray', linestyle='--', linewidth=0.8)
    ax.plot([0, -13], [25, 25], color='gray', linestyle='--', linewidth=0.8)
    ax.plot([30, -13], [50, 50], color='gray', linestyle='--', linewidth=0.8)
    
    # 4. Draw Dimension Lines (collinear segments)
    # We use double headed arrows or annotate with arrows
    arrow_props = dict(arrowstyle='<->', color='black', linewidth=1, shrinkA=0, shrinkB=0)
    
    # Width Segment 1 (0 to 30, y = -10)
    ax.annotate('', xy=(0, -10), xytext=(30, -10), arrowprops=arrow_props)
    ax.text(15, -8, "30", fontsize=9, ha='center', va='bottom', fontweight='semibold')
    
    # Width Segment 2 (30 to 70, y = -10)
    ax.annotate('', xy=(30, -10), xytext=(70, -10), arrowprops=arrow_props)
    ax.text(50, -8, "40", fontsize=9, ha='center', va='bottom', fontweight='semibold')
    
    # Width Segment 3 (70 to 100, y = -10)
    ax.annotate('', xy=(70, -10), xytext=(100, -10), arrowprops=arrow_props)
    ax.text(85, -8, "30", fontsize=9, ha='center', va='bottom', fontweight='semibold')
    
    # Height Segment 1 (0 to 25, x = -10)
    ax.annotate('', xy=(-10, 0), xytext=(-10, 25), arrowprops=arrow_props)
    ax.text(-12, 12.5, "25", fontsize=9, ha='right', va='center', fontweight='semibold', rotation=90)
    
    # Height Segment 2 (25 to 50, x = -10)
    ax.annotate('', xy=(-10, 25), xytext=(-10, 50), arrowprops=arrow_props)
    ax.text(-12, 37.5, "25", fontsize=9, ha='right', va='center', fontweight='semibold', rotation=90)
    
    # Hole Dimension
    # Draw arrow from center of circle to circle edge pointing outwards
    ax.annotate('', xy=(50 + 7.5*np.cos(np.pi/4), 25 + 7.5*np.sin(np.pi/4)), 
                xytext=(50 + 18*np.cos(np.pi/4), 25 + 18*np.sin(np.pi/4)),
                arrowprops=dict(arrowstyle='<-', color='black', linewidth=1))
    ax.text(50 + 19*np.cos(np.pi/4), 25 + 19*np.sin(np.pi/4), "⌀15", fontsize=9, ha='left', va='bottom', fontweight='semibold')
    
    # Notice that we did NOT draw the overall dimensions:
    # - Overall width (100) is NOT drawn.
    # - Overall height (50) is NOT drawn.
    
    plt.tight_layout()
    plt.savefig(filename, bbox_inches='tight')
    plt.close()
    print(f"Sample drawing PDF created successfully at: {filename}")

if __name__ == "__main__":
    create_sample_drawing("sample_part.pdf")
