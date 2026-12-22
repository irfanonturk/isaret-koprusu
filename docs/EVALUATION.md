**Evaluation and scope**

The application supports isolated recognition from 50 Turkish Sign Language words. It uses MediaPipe for landmarks and project-trained TensorFlow/Keras classifiers for word recognition. The input contract contains 32 time steps and 225 features.

The recorded local preview uses the `camera_final` bundle, a GRU with attention trained from scratch. The existing evaluation record contains 832 in-vocabulary and 2,910 outside-vocabulary samples.

| Recorded metric | Result |
|---|---:|
| Correctly accepted in-vocabulary examples, including rejected examples in the denominator | 82.69% |
| In-vocabulary coverage | 84.50% |
| Accuracy among accepted in-vocabulary predictions | 97.87% |
| Outside-vocabulary examples incorrectly accepted | 7.01% |

These are archived dataset results. The benchmark was seen during earlier model versions. It is not a newly recruited external participant group, and the record does not measure live camera accuracy. The values have not been re-estimated as part of publication preparation. An artifact hash and a passing software test do not establish recognition accuracy.

The older `models/research/` experiment uses a separate GRU/LSTM comparison and different results. Its validation-selected model is `lstm_2026`. Results from that experiment should not be mixed with the later camera model.

Recognition candidates require user confirmation before entering the text workflow. Unknown signs can still be incorrectly accepted. Model scores should not be interpreted as calibrated probabilities of correctness.

The avatar is an experimental adaptation of locally prepared motion references. Depth is estimated for visualization. Linguistic accuracy, facial grammar, unrestricted sentence translation and teaching effectiveness have not been independently validated.

Hardware-free tests cover confirmation, cancellation, lifecycle management, malformed input handling, local API boundaries and frontend interactions. Synthetic camera and microphone inputs in browser tests validate software behavior. They do not measure the recognition accuracy of human signing or speech.

Dataset and reference assets are acquired separately under their original terms. See [third-party notices](../THIRD_PARTY_NOTICES.md).
