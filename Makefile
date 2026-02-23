CC = clang++
CXX = $(CC)

INCDIR = ./include
SRCDIR = ./src
BINDIR = ./bin

CFLAGS = -std=c++17 -Wall -I/opt/homebrew/include/opencv4 -I$(INCDIR)
CXXFLAGS = $(CFLAGS)

LDFLAGS = -L/opt/homebrew/lib
LDLIBS = -framework AVFoundation -framework CoreMedia -framework CoreVideo \
         -framework CoreServices -framework CoreGraphics -framework AppKit \
         -framework OpenCL \
         -lopencv_core -lopencv_highgui -lopencv_video -lopencv_videoio \
         -lopencv_imgcodecs -lopencv_imgproc -lopencv_objdetect -lopencv_dnn

all: threshold morphology segmentation features_compute collectTraining classifier evaluate embedding_classifier

$(BINDIR):
	mkdir -p $(BINDIR)

threshold: $(SRCDIR)/threshold.o | $(BINDIR)
	$(CC) $^ -o $(BINDIR)/$@ $(LDFLAGS) $(LDLIBS)

morphology: $(SRCDIR)/morphology.o | $(BINDIR)
	$(CC) $^ -o $(BINDIR)/$@ $(LDFLAGS) $(LDLIBS)

segmentation: $(SRCDIR)/segmentation.o | $(BINDIR)
	$(CC) $^ -o $(BINDIR)/$@ $(LDFLAGS) $(LDLIBS)

features_compute: $(SRCDIR)/features_compute.o | $(BINDIR)
	$(CC) $^ -o $(BINDIR)/$@ $(LDFLAGS) $(LDLIBS)

collectTraining: $(SRCDIR)/collectTraining.o | $(BINDIR)
	$(CC) $^ -o $(BINDIR)/$@ $(LDFLAGS) $(LDLIBS)

classifier: $(SRCDIR)/classifier.o | $(BINDIR)
	$(CC) $^ -o $(BINDIR)/$@ $(LDFLAGS) $(LDLIBS)

evaluate: $(SRCDIR)/evaluate.o | $(BINDIR)
	$(CC) $^ -o $(BINDIR)/$@ $(LDFLAGS) $(LDLIBS)

embedding_classifier: $(SRCDIR)/embedding_classifier.o $(SRCDIR)/utilities.o | $(BINDIR)
	$(CC) $^ -o $(BINDIR)/$@ $(LDFLAGS) $(LDLIBS)

$(SRCDIR)/%.o: $(SRCDIR)/%.cpp
	$(CC) $(CXXFLAGS) -c $< -o $@

clean:
	rm -f $(SRCDIR)/*.o *~
	rm -f $(BINDIR)/*

.PHONY: all clean
