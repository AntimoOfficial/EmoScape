利用Qwen小模型（应该是蒸馏的）提取文本情感，推断适合风格  
Outputs:   
- V-A: [[0, 1], [0, 1]]  
- genre: 
```
PROMPTS_GNR = [
    "cinematic", "classical music", "orchestral", "baroque", "romantic era", 
    "lo-fi beats", "chillhop", "ambient", "atmospheric synth", "soundscape",
    "electronic dance", "house", "trance", "techno", "acid house", 
    "synth pop", "synthwave", "dream pop", "uplifting pop", "soft pop", 
    "acoustic guitar", "indie folk", "americana", "singer-songwriter", 
    "jazz", "funk", "soul", "r&b", "hip hop", 
    "rap", "female vocal rap", "trap beats", "world music", "latin groove",
    "bossa nova", "saxophone jazz", "retro 80s", "piano ballad", "romantic instrumental"
]
```

Qwen1.5-0.5B-Chat是最适合本任务的模型 虽然只是1.5代的，但目前是能用就行