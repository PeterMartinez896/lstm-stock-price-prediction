#hyperparameters
class Configuration:
    # Data parameters
    SEQUENCE_LENGTH = 60  # Number of time steps in each input sequence
    TARGET_COL = 'close'  # column predicted
    
    # Model parameters
    INPUT_SIZE = 5  
    HIDDEN_SIZE = 64
    NUM_LAYERS = 2
    DROPOUT = 0.2
    
    # Training parameters
    BATCH_SIZE = 32
    LEARNING_RATE = 1e-3
    NUM_EPOCHS = 200
    TEST_SIZE = 0.2  # % testing