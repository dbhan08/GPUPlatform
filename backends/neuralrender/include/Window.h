#pragma once

struct GLFWwindow;

class Window {
public:
    Window(int width, int height, const char* title);
    ~Window();

    bool shouldClose() const;
    void pollEvents();
    void setTitle(const char* title);
    void display(const float* pixels, int width, int height);

    enum class Key { W, A, S, D, Space, LShift, N, L };

    bool keyDown(Key k) const;
    void getMouseDelta(double& dx, double& dy);
    double deltaTime() const;

private:
    void createDisplayResources();

    GLFWwindow* window_ = nullptr;

    unsigned int texture_ = 0;
    unsigned int vao_ = 0;
    unsigned int shaderProgram_ = 0;

    double lastMouseX_ = 0.0;
    double lastMouseY_ = 0.0;
    double mouseDx_ = 0.0;
    double mouseDy_ = 0.0;
    bool firstMouse_ = true;
    double lastFrameTime_ = 0.0;
    double currentDt_ = 0.0;
};
