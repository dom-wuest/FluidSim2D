#include "recorder.h"

#include <cstdlib>
#include <stdexcept>

#if defined(_WIN32) || defined(WIN32)
#define POPEN _popen
#define PCLOSE _pclose
#define POPEN_WRITE_MODE "wb"
#define NULL_DEVICE "NUL"
#else
#include <csignal>
#define POPEN popen
#define PCLOSE pclose
#define POPEN_WRITE_MODE "w"
#define NULL_DEVICE "/dev/null"
#endif

static std::string quote(const std::string& s) {
	return "\"" + s + "\"";
}

// cmd.exe strips the outermost quotes of a command, so wrap it once more on windows
static std::string shellCommand(const std::string& cmd) {
#if defined(_WIN32) || defined(WIN32)
	return "\"" + cmd + "\"";
#else
	return cmd;
#endif
}

static bool endsWith(const std::string& s, const std::string& suffix) {
	return s.size() >= suffix.size() && s.compare(s.size() - suffix.size(), suffix.size(), suffix) == 0;
}

VideoRecorder::~VideoRecorder() {
	close();
}

void VideoRecorder::open(const RecordSettings& settings, uint32_t width, uint32_t height, const std::string& pixelFormat) {
	if (width % 2 != 0 || height % 2 != 0) {
		throw std::runtime_error("video recording requires an even width and height, got "
			+ std::to_string(width) + "x" + std::to_string(height));
	}

	// check that ffmpeg can be started at all, otherwise the pipe would silently swallow all frames
	std::string check = quote(settings.ffmpeg) + " -version >" NULL_DEVICE " 2>&1";
	if (std::system(shellCommand(check).c_str()) != 0) {
		throw std::runtime_error("could not run ffmpeg ('" + settings.ffmpeg + "'). "
			"Install it and make sure it is on your PATH, or pass its location with --ffmpeg");
	}

	std::string codec = endsWith(settings.outputFile, ".webm")
		? "-c:v libvpx-vp9 -crf 30 -b:v 0 -row-mt 1"
		: "-c:v libx264 -preset slow -crf 18 -movflags +faststart";

	std::string cmd = quote(settings.ffmpeg)
		+ " -hide_banner -loglevel error -y"
		+ " -f rawvideo -pix_fmt " + pixelFormat
		+ " -s " + std::to_string(width) + "x" + std::to_string(height)
		+ " -framerate " + std::to_string(settings.fps)
		+ " -i -"
		+ " " + codec + " -pix_fmt yuv420p"
		+ " " + quote(settings.outputFile);

#if !(defined(_WIN32) || defined(WIN32))
	// if ffmpeg exits early, report a write error instead of killing the application
	std::signal(SIGPIPE, SIG_IGN);
#endif

	pipe = POPEN(shellCommand(cmd).c_str(), POPEN_WRITE_MODE);
	if (!pipe) {
		throw std::runtime_error("failed to start ffmpeg");
	}
}

void VideoRecorder::writeFrame(const void* data, size_t size) {
	if (!pipe) {
		throw std::runtime_error("video recorder is not open");
	}
	if (std::fwrite(data, 1, size, pipe) != size) {
		throw std::runtime_error("failed to write frame to ffmpeg, see the ffmpeg output above");
	}
}

bool VideoRecorder::close() {
	if (!pipe) {
		return false;
	}
	int status = PCLOSE(pipe);
	pipe = nullptr;
	return status == 0;
}
