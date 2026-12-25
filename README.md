# Labelly - Image Captioning App (CNN + LSTM)

Labelly writes a caption for an image you upload. A pretrained Xception network turns the image into a feature vector, and an LSTM decoder generates the caption one word at a time. I trained it on Flickr8k and built a small Streamlit app to try it on your own images.

## How it works

Image → Xception → image feature vector  
Text → tokenizer → embedding → LSTM decoder → caption

- Encoder: Xception, pretrained on ImageNet
- Decoder: LSTM, trained with teacher forcing
- Inference: greedy decoding
- Metric: BLEU-1

The steps, from raw data to the app:

1. Clean and tokenize the captions, and add start/end tokens
2. Extract image features with Xception
3. Train the LSTM decoder on the features and captions
4. Check the captions with BLEU
5. Serve the model in the Streamlit app

## Dataset

Flickr8k: 8,000 images with 5 captions each (40,000 captions). It isn't included here because of its size and licence. The source link is in `data/data_source.txt`.

## Tools

Python, TensorFlow/Keras, NLTK (for BLEU), Streamlit

## Results

BLEU-1 is above 0.5 on Flickr8k, and the captions are mostly grammatical and match what's in the image.

I report BLEU-1 only. The dataset is small, and I didn't want to claim more than it can show.

## The app

Upload a JPG or PNG and the app shows the image with its generated caption.

## Limitations

- Small training set, so captions can be generic
- No attention mechanism
- Greedy decoding, no beam search

This is a learning project, not a production system.

## What I'd try next

- Attention
- Beam search
- A larger dataset such as MS-COCO
- More varied captions
