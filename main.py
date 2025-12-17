import os
import numpy as np
from music21 import converter, instrument, note, chord, stream
import tensorflow as tf
from tensorflow import keras

Sequential = keras.models.Sequential
LSTM = keras.layers.LSTM
Dense = keras.layers.Dense
Dropout = keras.layers.Dropout
Activation = keras.layers.Activation
to_categorical = keras.utils.to_categorical

# 1️⃣ Load MIDI files
def get_notes(midi_folder='data'):
    notes = []
    for file in os.listdir(midi_folder):
        if file.endswith(".mid"):
            midi = converter.parse(os.path.join(midi_folder, file))
            print(f"Parsing {file}")
            parts = instrument.partitionByInstrument(midi)
            if parts:  # If instrument parts exist
                notes_to_parse = parts.parts[0].recurse()
            else:
                notes_to_parse = midi.flat.notes

            for element in notes_to_parse:
                if isinstance(element, note.Note):
                    notes.append(str(element.pitch))
                elif isinstance(element, chord.Chord):
                    notes.append('.'.join(str(n) for n in element.normalOrder))
    return notes

notes = get_notes()
print(f"Total notes/chords: {len(notes)}")

# 2️⃣ Prepare sequences for training
sequence_length = 50
pitchnames = sorted(set(notes))
note_to_int = {note: number for number, note in enumerate(pitchnames)}

network_input = []
network_output = []

for i in range(len(notes) - sequence_length):
    seq_in = notes[i:i + sequence_length]
    seq_out = notes[i + sequence_length]
    network_input.append([note_to_int[n] for n in seq_in])
    network_output.append(note_to_int[seq_out])

n_patterns = len(network_input)
network_input = np.reshape(network_input, (n_patterns, sequence_length, 1))
network_input = network_input / float(len(pitchnames))
network_output = to_categorical(network_output)

# 3️⃣ Build LSTM model
model = Sequential()
model.add(LSTM(512, input_shape=(network_input.shape[1], network_input.shape[2]), return_sequences=True))
model.add(Dropout(0.3))
model.add(LSTM(512))
model.add(Dense(256))
model.add(Dropout(0.3))
model.add(Dense(len(pitchnames)))
model.add(Activation('softmax'))

model.compile(loss='categorical_crossentropy', optimizer='adam')

# 4️⃣ Train model
# NOTE: For demo, we can use few epochs. For real training, use 50-100+
model.fit(network_input, network_output, epochs=50, batch_size=64)

# 5️⃣ Generate music
def generate_notes(model, network_input, pitchnames, note_to_int, n_notes=200):
    start = np.random.randint(0, len(network_input)-1)
    pattern = network_input[start].flatten().tolist()
    int_to_note = {number: note for note, number in note_to_int.items()}
    prediction_output = []

    for note_index in range(n_notes):
        prediction_input = np.reshape(pattern, (1, len(pattern), 1))
        prediction_input = prediction_input / float(len(pitchnames))
        prediction = model.predict(prediction_input, verbose=0)
        index = np.argmax(prediction)
        result = int_to_note[index]
        prediction_output.append(result)
        pattern.append(index)
        pattern = pattern[1:]
    return prediction_output

prediction_output = generate_notes(model, network_input, pitchnames, note_to_int)

# 6️⃣ Convert output to MIDI
def create_midi(prediction_output, output_file='output/generated.mid'):
    offset = 0
    output_notes = []
    for pattern in prediction_output:
        if ('.' in pattern) or pattern.isdigit():
            chord_notes = pattern.split('.')
            chord_notes = [note.Note(int(n)) for n in chord_notes]
            new_chord = chord.Chord(chord_notes)
            new_chord.offset = offset
            output_notes.append(new_chord)
        else:
            new_note = note.Note(pattern)
            new_note.offset = offset
            output_notes.append(new_note)
        offset += 0.5
    midi_stream = stream.Stream(output_notes)
    midi_stream.write('midi', fp=output_file)

create_midi(prediction_output)
print("🎵 Music generated! Check output/generated.mid")
