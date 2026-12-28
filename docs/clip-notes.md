# Stage 0 · CLIP reading notes

- CLIP trains an image encoder and a text encoder on paired images and captions. Both project into the same embedding space. During training, each caption competes against the other captions in the batch for its image, and each image competes in the reverse direction. [Radford et al., Learning Transferable Visual Models From Natural Language Supervision](https://proceedings.mlr.press/v139/radford21a.html)
- Separate encoders let a retrieval system compute image vectors in advance and embed each new query once. With unit-normalized embeddings, a dot product gives cosine similarity. The Hugging Face example shows how to load the model and preprocess inputs. [Hugging Face Computer Vision Course](https://huggingface.co/learn/computer-vision-course/unit4/multimodal-models/clip-and-relatives/clip)
- Zero-shot classification compares a picture with textual descriptions of candidate labels. The same image–text comparison can rank candidate images for a query. [OpenAI, CLIP](https://openai.com/index/clip/) · [OpenCV, Introduction to CLIP](https://opencv.org/clip/) · [GeeksforGeeks, CLIP overview](https://www.geeksforgeeks.org/deep-learning/clip-contrastive-language-image-pretraining/)

## Applying CLIP to the assessment

- Start with full frames and retain their timestamps. Record the sampling interval, model checkpoint, and how frame scores become video scores so later stages can use the same baseline.
- Review misses to see whether the relevant moment fell between samples, the object occupied a small part of the frame, or the image showed the objects without the requested interaction.
- A top-ranked frame can still be irrelevant. Evaluate rejection on both queries with a valid match and queries with no valid match.
- Pooling frame scores can erase event order. Test queries for both directions of a sequence and verify that matched timestamps follow the requested direction.
