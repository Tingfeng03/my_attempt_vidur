"""Order future events by simulated time."""

from .models import Event
from queue import PriorityQueue


class EventQueue:
    def __init__(self):
        self.event_queue = PriorityQueue()
        self.insertion_counter = 0


    def push(self, event: Event) -> None:
        """Add an event, preserving stable order for equal timestamps."""
        self.event_queue.put((event.time, self.insertion_counter, event))
        self.insertion_counter += 1

    def pop(self) -> Event:
        """Remove the earliest event."""
        return self.event_queue.get()[2]

    def get_earliest_timestamp(self) -> float:
        """get the earliest timestamp"""
        return self.event_queue.queue[0][0]

    def __bool__(self) -> bool:
        """Report whether any events remain."""
        return not self.event_queue.empty()
