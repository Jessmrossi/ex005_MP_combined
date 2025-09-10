# switch to PPR_barcoding environment
from moviepy.editor import VideoFileClip
import os
folder = 'Z:/Chaperone_subgroup/NickM/Chaperones/Mass_photometer/250603_trial/csv/movies'

# Iterate through all files in the folder
for file in os.listdir(folder):
    if file.endswith('.mp4'):
        filename = os.path.splitext(file)[0]
        # Load the MP4 file
        video = VideoFileClip(f"{folder}/{file}")

        # video = video.resize(0.5)  # Reduce size by 50%
        video = video.subclip(1, 30)
        video.write_gif(f"{folder}/{filename}_short.gif", fps=3)
