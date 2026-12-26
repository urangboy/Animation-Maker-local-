# Exporting Animations from Anim Maker into Godot 4

1. Generate an animation in **Anim Maker** and pick your favorite take out of the 4 variations.
2. In **3. Fix & Clean Motion**:
   - Turn **Loop** ON for repeating cycles (walk, run, idle). Anim Maker automatically appends `_loop` to your clip name so Godot imports it as looping!
   - Turn **In-Place** ON if your Godot `CharacterBody3D` script moves the character with code. Leave **Root Motion** ON only if you want Godot to drive movement from the animation.
   - Keep **Foot Grounding** ON so shoes rest on the floor grid (`Y = 0`).
3. In **4. Export for Godot / 3D**:
   - Type a short Clip Name (e.g., `hammer_metal` or `walk_forward`).
   - Click **Export GLB (Godot Ready)**.
   - Your `.glb` file (uncompressed, containing your character + single animation clip) and `*_license.txt` note are saved into `output/`.
4. Drag the `.glb` file into your Godot 4 project `res://characters/` folder:
   - Double-click it in Godot or open an `AnimationPlayer` node: your clip (`walk_forward_loop` etc.) plays right away with looping already detected!
