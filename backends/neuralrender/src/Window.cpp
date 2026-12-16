#include "Window.h"

#include <cstdlib>
#include <iostream>

#include <glad/gl.h>
#include <GLFW/glfw3.h>


Window::Window(int width, int height, const char* title) {
    if (!glfwInit()) {
        std::cerr << "GLFW error: glfwInit failed" << std::endl;
        std::exit(1);
    }

    glfwWindowHint(GLFW_CONTEXT_VERSION_MAJOR, 4);
    glfwWindowHint(GLFW_CONTEXT_VERSION_MINOR, 6);
    glfwWindowHint(GLFW_OPENGL_PROFILE, GLFW_OPENGL_CORE_PROFILE);

    window_ = glfwCreateWindow(width, height, title, nullptr, nullptr);
    if (!window_) {
        std::cerr << "GLFW error: glfwCreateWindow failed" << std::endl;
        glfwTerminate();
        std::exit(1);
    }

    glfwMakeContextCurrent(window_);
    glfwSetInputMode(window_, GLFW_CURSOR, GLFW_CURSOR_DISABLED);

    if (!gladLoadGL(glfwGetProcAddress)) {
        std::cerr << "OpenGL error: failed to initialize GLAD" << std::endl;
        std::exit(1);
    }

    createDisplayResources();
}

Window::~Window() {
    if (window_) {
        glfwDestroyWindow(window_);
    }
    glfwTerminate();
}

bool Window::shouldClose() const {
    return glfwWindowShouldClose(window_);
}

void Window::setTitle(const char* title) {
    glfwSetWindowTitle(window_, title);
}


bool Window::keyDown(Key k) const {
    int glfwKey = 0;

    switch (k) {
        case Key::W:      glfwKey = GLFW_KEY_W;          break;
        case Key::A:      glfwKey = GLFW_KEY_A;          break;
        case Key::S:      glfwKey = GLFW_KEY_S;          break;
        case Key::D:      glfwKey = GLFW_KEY_D;          break;
        case Key::Space:  glfwKey = GLFW_KEY_SPACE;      break;
        case Key::LShift: glfwKey = GLFW_KEY_LEFT_SHIFT; break;
        case Key::N:      glfwKey = GLFW_KEY_N;          break;
        case Key::L:      glfwKey = GLFW_KEY_L;          break;
    }

    return glfwGetKey(window_, glfwKey) == GLFW_PRESS;
}

void Window::getMouseDelta(double& dx, double& dy) {
    dx = mouseDx_;
    dy = mouseDy_;

    mouseDx_ = 0.0;
    mouseDy_ = 0.0;
}


double Window::deltaTime() const {
    return currentDt_;
}

void Window::pollEvents() {
    glfwPollEvents();

    if (glfwGetKey(window_, GLFW_KEY_ESCAPE) == GLFW_PRESS) {
        glfwSetWindowShouldClose(window_, GLFW_TRUE);
    }


    double now = glfwGetTime();
    if (lastFrameTime_ == 0.0) {
        currentDt_ = 0.0;
    } else {
        currentDt_ = now - lastFrameTime_;
    }
    lastFrameTime_ = now;

    double mx, my;
    glfwGetCursorPos(window_, &mx, &my);

    if (firstMouse_) {
        lastMouseX_ = mx;
        lastMouseY_ = my;
        firstMouse_ = false;
        mouseDx_ = 0.0;
        mouseDy_ = 0.0;
    } else {
        mouseDx_ += mx - lastMouseX_;
        mouseDy_ += my - lastMouseY_;

        lastMouseX_ = mx;
        lastMouseY_ = my;
    }
}

void Window::display(const float* pixels, int width, int height) {
    glViewport(0, 0, width, height);
    glClear(GL_COLOR_BUFFER_BIT);

    glBindTexture(GL_TEXTURE_2D, texture_);
    glTexImage2D(
        GL_TEXTURE_2D,
        0,
        GL_RGBA32F,
        width,
        height,
        0,
        GL_RGBA,
        GL_FLOAT,
        pixels
    );

    glUseProgram(shaderProgram_);
    glBindVertexArray(vao_);
    glActiveTexture(GL_TEXTURE0);
    glBindTexture(GL_TEXTURE_2D, texture_);
    glUniform1i(glGetUniformLocation(shaderProgram_, "imageTexture"), 0);

    glDrawArrays(GL_TRIANGLES, 0, 3);

    glfwSwapBuffers(window_);
}

void Window::createDisplayResources() {
    glGenTextures(1, &texture_);
    glBindTexture(GL_TEXTURE_2D, texture_);

    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_LINEAR);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_LINEAR);

    glGenVertexArrays(1, &vao_);

    const char* vertexShaderSource = R"(
        #version 460 core

        out vec2 uv;

        void main() {
            vec2 positions[3] = vec2[](
                vec2(-1.0, -1.0),
                vec2( 3.0, -1.0),
                vec2(-1.0,  3.0)
            );

            vec2 texCoords[3] = vec2[](
                vec2(0.0, 0.0),
                vec2(2.0, 0.0),
                vec2(0.0, 2.0)
            );

            gl_Position = vec4(positions[gl_VertexID], 0.0, 1.0);
            uv = texCoords[gl_VertexID];
        }
    )";

    const char* fragmentShaderSource = R"(
        #version 460 core

        in vec2 uv;
        out vec4 fragColor;

        uniform sampler2D imageTexture;

        void main() {
            fragColor = texture(imageTexture, uv);
        }
    )";

    char log[1024];
    int success = 0;

    unsigned int vertexShader = glCreateShader(GL_VERTEX_SHADER);
    glShaderSource(vertexShader, 1, &vertexShaderSource, nullptr);
    glCompileShader(vertexShader);

    glGetShaderiv(vertexShader, GL_COMPILE_STATUS, &success);
    if (!success) {
        glGetShaderInfoLog(vertexShader, sizeof(log), nullptr, log);
        std::cerr << "OpenGL error: vertex shader compile failed\n" << log << std::endl;
        std::exit(1);
    }

    unsigned int fragmentShader = glCreateShader(GL_FRAGMENT_SHADER);
    glShaderSource(fragmentShader, 1, &fragmentShaderSource, nullptr);
    glCompileShader(fragmentShader);

    glGetShaderiv(fragmentShader, GL_COMPILE_STATUS, &success);
    if (!success) {
        glGetShaderInfoLog(fragmentShader, sizeof(log), nullptr, log);
        std::cerr << "OpenGL error: fragment shader compile failed\n" << log << std::endl;
        std::exit(1);
    }

    shaderProgram_ = glCreateProgram();
    glAttachShader(shaderProgram_, vertexShader);
    glAttachShader(shaderProgram_, fragmentShader);
    glLinkProgram(shaderProgram_);

    glGetProgramiv(shaderProgram_, GL_LINK_STATUS, &success);
    if (!success) {
        glGetProgramInfoLog(shaderProgram_, sizeof(log), nullptr, log);
        std::cerr << "OpenGL error: shader program link failed\n" << log << std::endl;
        std::exit(1);
    }

    glDeleteShader(vertexShader);
    glDeleteShader(fragmentShader);
}
