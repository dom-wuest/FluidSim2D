#pragma once

#include <cstdio>
#include <cstdint>
#include <string>

// Settings for offline video capture, set via the command line interface
struct RecordSettings {
	std::string outputFile;			// empty = no recording
	std::string ffmpeg = "ffmpeg";	// ffmpeg executable (name on PATH or full path)
	uint32_t frames = 600;			// number of video frames to record
	uint32_t fps = 60;				// frame rate of the video
	uint32_t stepsPerFrame = 20;	// simulation steps between two recorded frames

	bool enabled() const { return !outputFile.empty(); }
};

// Streams raw frames into an ffmpeg process, which encodes them into a video file.
// The codec is chosen by the file extension: .webm -> VP9, anything else -> H.264 (.mp4)
class VideoRecorder {
public:
	~VideoRecorder();

	// starts ffmpeg, throws std::runtime_error if ffmpeg is not available
	void open(const RecordSettings& settings, uint32_t width, uint32_t height, const std::string& pixelFormat);
	// writes one frame of width * height * 4 bytes, throws if ffmpeg stopped accepting data
	void writeFrame(const void* data, size_t size);
	// finishes the video, returns true if ffmpeg exited successfully
	bool close();

	bool isOpen() const { return pipe != nullptr; }

private:
	FILE* pipe = nullptr;
};
